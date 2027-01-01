// Public constrained-parameter names through the shipped C ABI.
//
// The compiler already owns CmdStan's naming rules through ParamView:
// scalars are bare, containers are indexed even at length one, and matrices
// carry row/column indices in column-major order. This test is intentionally
// at the ABI boundary so a second flattening policy in capi.cpp cannot drift.
#include "../runtime/ext/bridgestan.h"
#include "build_expectations.hpp"
#include "env_helpers.hpp"

#include <stanli/capi.h>
#include <stanli/threading.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <new>
#include <random>
#include <sstream>
#include <string>
#include <atomic>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

// operator new counts the requests whose size is g_watch_size_a or
// g_watch_size_b, on every thread, and throws std::bad_alloc for the one
// whose 1-based number is g_fail_at (0 never throws). The replacement routes
// every form through malloc and free so that allocations inside the runtime
// library are seen too. Tests use it to make copying one message fail.
static std::atomic<std::size_t> g_watch_size_a{0};
static std::atomic<std::size_t> g_watch_size_b{0};
static std::atomic<int64_t> g_watched_allocs{0};
static std::atomic<int64_t> g_fail_at{0};
static std::atomic<bool> g_watch_only_caller{false};
static std::thread::id g_watch_caller_tid{};

#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
#define STANLI_TEST_SANITIZER_ACTIVE 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer) || __has_feature(address_sanitizer)
#define STANLI_TEST_SANITIZER_ACTIVE 1
#endif
#endif

#if !defined(STANLI_TEST_SANITIZER_ACTIVE)
static void* test_alloc(std::size_t n) {
  if (n != 0 &&
      (n == g_watch_size_a.load(std::memory_order_relaxed) ||
       n == g_watch_size_b.load(std::memory_order_relaxed)) &&
      (!g_watch_only_caller.load(std::memory_order_acquire) ||
       std::this_thread::get_id() == g_watch_caller_tid)) {
    const int64_t k = ++g_watched_allocs;
    if (k == g_fail_at.load(std::memory_order_relaxed)) throw std::bad_alloc();
  }
  if (void* p = std::malloc(n == 0 ? 1 : n)) return p;
  throw std::bad_alloc();
}
void* operator new(std::size_t n) { return test_alloc(n); }
void* operator new[](std::size_t n) { return test_alloc(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
  try {
    return test_alloc(n);
  } catch (const std::bad_alloc&) {
    return nullptr;
  }
}
void* operator new[](std::size_t n, const std::nothrow_t& tag) noexcept {
  return operator new(n, tag);
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept {
  std::free(p);
}
#endif

namespace {

static stanli_run_callbacks abi9_cb(
    stanli_sample_poll_cb poll = nullptr, void* poll_user = nullptr,
    stanli_sample_progress_cb progress = nullptr, void* progress_user = nullptr,
    stanli_sample_draw_cb draw = nullptr, void* draw_user = nullptr,
    stanli_draw_cb step = nullptr, void* step_user = nullptr,
    stanli_path_cb path = nullptr, void* path_user = nullptr,
    int* interrupted = nullptr) {
  stanli_run_callbacks cb;
  stanli_run_callbacks_init(&cb);
  cb.poll = poll;
  cb.poll_user = poll_user;
  cb.progress = progress;
  cb.progress_user = progress_user;
  cb.draw = draw;
  cb.draw_user = draw_user;
  cb.step = step;
  cb.step_user = step_user;
  cb.path = path;
  cb.path_user = path_user;
  cb.interrupted = interrupted;
  return cb;
}

static int abi9_grad(stanli_model* m, const double* q, double* lp, double* g) {
  return stanli_grad(m, q, 1, lp, g, nullptr, 0);
}
static int abi9_grad_err(stanli_model* m, const double* q, double* lp,
                         double* g, char* err, size_t err_len) {
  return stanli_grad(m, q, 1, lp, g, err, err_len);
}
static int abi9_hessian(stanli_model* m, const double* q, double* lp, double* g,
                        double* h, char* err, size_t err_len) {
  return stanli_hessian(m, q, lp, g, h, nullptr, err, err_len);
}
static int abi9_hessian_with_poll(stanli_model* m, const double* q, double* lp,
                                  double* g, double* h,
                                  stanli_sample_poll_cb poll, void* poll_user,
                                  int* interrupted, char* err, size_t err_len) {
  auto cb = abi9_cb(poll, poll_user, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, interrupted);
  return stanli_hessian(m, q, lp, g, h, &cb, err, err_len);
}
static stanli_model* abi9_model_new_from_stan(const char* code,
                                              const char* data,
                                              const stanli_model_opts* o,
                                              char* err, size_t err_len) {
  return stanli_model_new_from_stan(code, nullptr, data, o, err, err_len);
}
static stanli_model* abi9_model_new_from_stan_named(const char* code,
                                                    const char* filename,
                                                    const char* data,
                                                    const stanli_model_opts* o,
                                                    char* err, size_t err_len) {
  return stanli_model_new_from_stan(code, filename, data, o, err, err_len);
}
static stanli_compilation* abi9_compile_stan(const char* code, const char* fn,
                                             const char* const* inc,
                                             size_t inc_n) {
  return stanli_compile_stan(code, fn, inc, inc_n, 0);
}
static stanli_compilation* abi9_compile_stan_for_model(const char* code,
                                                       const char* fn,
                                                       const char* const* inc,
                                                       size_t inc_n) {
  return stanli_compile_stan(code, fn, inc, inc_n, 1);
}
static char* abi9_bridgestan_data(const char* data, const char* mir,
                                  const char* name, char* err, size_t err_len) {
  return stanli_model_bridgestan_data(nullptr, data, mir, name, err, err_len);
}
static int abi9_unconstrain_inits(stanli_model* m, const char* json, double* q,
                                  char* err, size_t err_len) {
  return stanli_unconstrain_inits(
      m, json, nullptr, 0, q, (size_t)stanli_n_unconstrained(m), err, err_len);
}
static int abi9_unconstrain_inits_partial(stanli_model* m, const char* json,
                                          const double* fb, size_t fb_len,
                                          double* q, size_t q_len, char* err,
                                          size_t err_len) {
  return stanli_unconstrain_inits(m, json, fb, fb_len, q, q_len, err, err_len);
}
static stanli_model* abi9_model_whiten(
    const stanli_model* inner, const double* q_hat, int64_t n,
    const int64_t* perm, const int64_t* col_ptr, const int64_t* row_idx,
    const double* values, int64_t nnz, char* err, size_t err_len) {
  return stanli_model_whiten(inner, q_hat, n, perm, col_ptr, row_idx, values,
                             nnz, 0, nullptr, nullptr, nullptr, err, err_len);
}
static stanli_model* abi9_model_whiten_lowrank(
    const stanli_model* inner, const double* q_hat, int64_t n,
    const int64_t* perm, const int64_t* col_ptr, const int64_t* row_idx,
    const double* values, int64_t nnz, int64_t k, const double* c,
    const double* b, const double* w, char* err, size_t err_len) {
  return stanli_model_whiten(inner, q_hat, n, perm, col_ptr, row_idx, values,
                             nnz, k, c, b, w, err, err_len);
}
static void abi9_wa_seed(stanli_model* m, uint32_t seed) {
  stanli_wa_seed(m, seed, 0);
}
static void abi9_wa_seed_chain(stanli_model* m, uint32_t seed, uint32_t chain) {
  stanli_wa_seed(m, seed, chain);
}
static int64_t abi9_diagnose_text(const double* draws, int64_t nc, int64_t nd,
                                  int64_t ncol, const char* const* names,
                                  const double* stats, int max_depth, char* out,
                                  size_t out_len) {
  return stanli_diagnose_report(draws, nc, nd, ncol, names, stats, max_depth,
                                nullptr, nullptr, out, out_len);
}
static int abi9_diagnose_counts(const double* draws, int64_t nc, int64_t nd,
                                int64_t ncol, const double* stats,
                                int max_depth, int* n_failed, int* n_unavail) {
  return stanli_diagnose_report(draws, nc, nd, ncol, nullptr, stats, max_depth,
                                n_failed, n_unavail, nullptr, 0) > 0
             ? 0
             : 1;
}
static int abi9_run_pathfinder(stanli_model* m, uint32_t seed, int chain_id,
                               int num_draws, double* values, double* lp,
                               double* lpa, double* sum, stanli_path_cb path,
                               void* path_user, char* err, size_t err_len) {
  stanli_pathfinder_opts po;
  stanli_pathfinder_opts_init(&po);
  po.seed = seed;
  po.chain_id = chain_id;
  po.num_draws = num_draws;
  int64_t got = 0;
  auto cb = abi9_cb(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, path, path_user);
  return stanli_pathfinder(m, &po, values, lp, lpa, nullptr, &got, sum, &cb,
                           err, err_len);
}
static int abi9_run_pathfinder_values_with_poll(
    stanli_model* m, uint32_t seed, int chain_id, int num_draws, double* values,
    double* lp, double* lpa, double* sum, stanli_path_cb path, void* path_user,
    stanli_sample_poll_cb poll, void* poll_user, int* interrupted, char* err,
    size_t err_len) {
  stanli_pathfinder_opts po;
  stanli_pathfinder_opts_init(&po);
  po.seed = seed;
  po.chain_id = chain_id;
  po.num_draws = num_draws;
  int64_t got = 0;
  auto cb = abi9_cb(poll, poll_user, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, path, path_user, interrupted);
  return stanli_pathfinder(m, &po, values, lp, lpa, nullptr, &got, sum, &cb,
                           err, err_len);
}
static int abi9_pathfinder_inits(stanli_model* m, uint32_t seed, int chain_id,
                                 int chains, int ni, int ne, int hs, double ir,
                                 double* inits, stanli_path_cb path,
                                 void* path_user, char* err, size_t err_len) {
  stanli_pathfinder_init_opts po;
  stanli_pathfinder_init_opts_init(&po);
  po.num_iterations = ni;
  po.num_elbo_draws = ne;
  po.history_size = hs;
  po.init_radius = ir;
  auto cb = abi9_cb(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, path, path_user);
  return stanli_pathfinder_inits(m, seed, chain_id, chains, &po, inits, &cb,
                                 err, err_len);
}
static int abi9_sample_multi_metric(
    stanli_model* m, const stanli_sample_opts* o, const stanli_metric_opts* mo,
    int refresh, double* draws, double* stats, double* values,
    stanli_sample_progress_cb prog, void* prog_user, stanli_sample_poll_cb poll,
    void* poll_user, int* interrupted, stanli_sample_report* rep, char* err,
    size_t err_len) {
  stanli_sample_opts copy;
  if (o) {
    copy = *o;
    copy.refresh = refresh;
    copy.log_messages = 1;
  }
  auto cb = abi9_cb(poll, poll_user, prog, prog_user, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr, interrupted);
  return stanli_sample(m, o ? &copy : nullptr, mo, nullptr, draws, stats,
                       values, &cb, rep, err, err_len);
}
static int abi9_sample_multi_stream(
    stanli_model* m, const stanli_sample_opts* o, const stanli_metric_opts* mo,
    const stanli_adapt_opts* ao, int refresh, int compute_values,
    int log_messages, double* draws, double* stats, double* values,
    stanli_sample_draw_cb draw, void* draw_user, stanli_sample_progress_cb prog,
    void* prog_user, stanli_sample_poll_cb poll, void* poll_user,
    int* interrupted, stanli_sample_report* rep, int64_t* grad_evals,
    double* setup_s, char* err, size_t err_len) {
  stanli_sample_opts copy;
  if (o) {
    copy = *o;
    copy.refresh = refresh;
    copy.compute_values = compute_values;
    copy.log_messages = log_messages;
    copy.allow_relaxed = 1;
  }
  std::vector<stanli_sample_report> local_rep;
  stanli_sample_report* rptr = rep;
  if (!rptr && o && (grad_evals || setup_s) && o->chains > 0) {
    local_rep.resize((size_t)o->chains);
    for (auto& r : local_rep) stanli_sample_report_init(&r);
    rptr = local_rep.data();
  }
  auto cb = abi9_cb(poll, poll_user, prog, prog_user, draw, draw_user, nullptr,
                    nullptr, nullptr, nullptr, interrupted);
  const int rc = stanli_sample(m, o ? &copy : nullptr, mo, ao, draws, stats,
                               values, &cb, rptr, err, err_len);
  if (rptr && o && o->chains > 0) {
    if (grad_evals)
      for (int c = 0; c < o->chains; ++c) grad_evals[c] = rptr[c].n_grad_evals;
    if (setup_s) {
      double mx = 0.0;
      for (int c = 0; c < o->chains; ++c)
        mx = std::max(mx, rptr[c].setup_seconds);
      *setup_s = mx;
    }
  }
  return rc;
}
static int abi9_sample_stream_stats_init(stanli_model* m, uint32_t seed,
                                         int warmup, int samples, double delta,
                                         const double* init, double* draws,
                                         double* stats, stanli_draw_cb step,
                                         void* step_user, char* err,
                                         size_t err_len) {
  struct Bridge {
    int warmup;
    stanli_draw_cb fn;
    void* user;
    static void on_progress(int32_t, int64_t iter, int64_t, int32_t is_wu,
                            int64_t, int64_t, void* p) {
      auto* b = static_cast<Bridge*>(p);
      if (b->fn)
        b->fn((int32_t)(is_wu ? iter - 1 : iter - 1 - b->warmup), is_wu,
              b->user);
    }
  } bridge{warmup, step, step_user};
  stanli_sample_opts so;
  stanli_sample_opts_init(&so);
  so.seed = seed;
  so.chains = 1;
  so.chain_id = 1;
  so.warmup = warmup;
  so.samples = samples;
  so.delta = delta;
  so.inits = init;
  so.refresh = step ? 1 : 0;
  so.log_messages = 1;
  auto cb =
      abi9_cb(nullptr, nullptr, step ? &Bridge::on_progress : nullptr, &bridge);
  return stanli_sample(m, &so, nullptr, nullptr, draws, stats, nullptr, &cb,
                       nullptr, err, err_len);
}
static int abi9_sample_walnuts_stream(stanli_model* m, uint32_t seed,
                                      int warmup, int samples, double max_err,
                                      double* draws, stanli_draw_cb step,
                                      void* step_user, char* err,
                                      size_t err_len) {
  stanli_walnuts_opts wo;
  stanli_walnuts_opts_init(&wo);
  wo.seed = seed;
  wo.chain_id = 1;
  wo.warmup = warmup;
  wo.samples = samples;
  wo.max_error = max_err;
  auto cb = abi9_cb(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, step,
                    step_user);
  return stanli_sample_walnuts(m, &wo, draws, nullptr, nullptr, nullptr, &cb,
                               err, err_len);
}
static int abi9_sample_walnuts_stats_init(stanli_model* m, uint32_t seed,
                                          int chain_id, int warmup, int samples,
                                          double max_err, double init_r,
                                          const double* init, double* draws,
                                          double* stats, stanli_draw_cb step,
                                          void* step_user, char* err,
                                          size_t err_len) {
  stanli_walnuts_opts wo;
  stanli_walnuts_opts_init(&wo);
  wo.seed = seed;
  wo.chain_id = chain_id;
  wo.warmup = warmup;
  wo.samples = samples;
  wo.max_error = max_err;
  wo.init_radius = init_r;
  wo.init = init;
  auto cb = abi9_cb(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, step,
                    step_user);
  return stanli_sample_walnuts(m, &wo, draws, stats, nullptr, nullptr, &cb, err,
                               err_len);
}
static int abi9_sample_walnuts_values_with_poll(
    stanli_model* m, uint32_t seed, int chain_id, int warmup, int samples,
    double max_err, double init_r, const double* init, double* draws,
    double* stats, double* values, stanli_draw_cb step, void* step_user,
    stanli_sample_poll_cb poll, void* poll_user, int* interrupted, char* err,
    size_t err_len) {
  stanli_walnuts_opts wo;
  stanli_walnuts_opts_init(&wo);
  wo.seed = seed;
  wo.chain_id = chain_id;
  wo.warmup = warmup;
  wo.samples = samples;
  wo.max_error = max_err;
  wo.init_radius = init_r;
  wo.init = init;
  auto cb = abi9_cb(poll, poll_user, nullptr, nullptr, nullptr, nullptr, step,
                    step_user, nullptr, nullptr, interrupted);
  return stanli_sample_walnuts(m, &wo, draws, stats, values, nullptr, &cb, err,
                               err_len);
}
static char* abi9_stan_to_mir_with_opts(const char* code,
                                        const char* const* inc, size_t inc_n,
                                        char* err, size_t err_len) {
  stanli_compilation* c = stanli_compile_stan(code, nullptr, inc, inc_n, 0);
  if (!c) {
    if (err && err_len) std::snprintf(err, err_len, "out of memory");
    return nullptr;
  }
  const char* mir = stanli_compilation_mir(c);
  if (!mir) {
    const char* e = stanli_compilation_error(c);
    if (err && err_len)
      std::snprintf(err, err_len, "%s", e ? e : "compile failed");
    stanli_compilation_free(c);
    return nullptr;
  }
  const size_t n = std::strlen(mir);
  char* out = static_cast<char*>(std::malloc(n + 1));
  std::memcpy(out, mir, n + 1);
  stanli_compilation_free(c);
  return out;
}

int failures = 0;

std::string slurp(const char* path) {
  std::ifstream f(path);
  std::ostringstream out;
  out << f.rdbuf();
  return out.str();
}

void expect_eq(const char* what, const std::string& got,
               const std::string& want) {
  if (got == want) return;
  ++failures;
  std::printf("FAIL %s\n  got  %s\n  want %s\n", what, got.c_str(),
              want.c_str());
}

void expect_true(const std::string& what, bool ok) {
  if (ok) return;
  ++failures;
  std::printf("FAIL %s\n", what.c_str());
}

void expect_near(const std::string& what, double got, double want) {
  const double tol = 2e-12 * std::max(1.0, std::fabs(want));
  if (std::fabs(got - want) <= tol) return;
  ++failures;
  std::printf("FAIL %s: got %.17g want %.17g\n", what.c_str(), got, want);
}

// A model from Stan source, or null when this build has no embedded stanc.
stanli_model* from_stan(const char* code, const char* data = "{}") {
  if (!stanli_has_embedded_stanc()) return nullptr;
  char err[8192]{};
  stanli_model* m =
      abi9_model_new_from_stan(code, data, nullptr, err, sizeof err);
  if (m == nullptr) {
    ++failures;
    std::printf("FAIL compiling a test model: %s\n", err);
  }
  return m;
}

void expect_names(const char* fixture, const std::string& data,
                  const std::vector<std::string>& expected,
                  const std::vector<double>& q = {},
                  const std::vector<double>& expected_values = {},
                  int64_t expected_wa_gq_start = -1) {
  const std::string mir = slurp(fixture);
  char err[8192]{};
  stanli_model* model = stanli_model_new_with_opts(mir.c_str(), data.c_str(),
                                                   nullptr, err, sizeof err);
  if (model == nullptr) {
    ++failures;
    std::printf("FAIL model construction for %s: %s\n", fixture, err);
    return;
  }

  const int64_t n = stanli_n_constrained(model);
  if (n != static_cast<int64_t>(expected.size())) {
    ++failures;
    std::printf("FAIL constrained count for %s: got %lld want %zu\n", fixture,
                static_cast<long long>(n), expected.size());
  }
  for (int64_t i = 0; i < n && i < static_cast<int64_t>(expected.size()); ++i) {
    const char* name = stanli_constrained_name(model, i);
    expect_eq((std::string(fixture) + " constrained name " + std::to_string(i))
                  .c_str(),
              name == nullptr ? "<null>" : name, expected[(size_t)i]);
  }
  if (expected_wa_gq_start >= 0 &&
      stanli_wa_n_generated_start(model) != expected_wa_gq_start) {
    ++failures;
    std::printf("FAIL generated-quantity start for %s: got %lld want %lld\n",
                fixture,
                static_cast<long long>(stanli_wa_n_generated_start(model)),
                static_cast<long long>(expected_wa_gq_start));
  }
  if (!q.empty()) {
    std::vector<double> values((size_t)n);
    if (stanli_n_unconstrained(model) != static_cast<int64_t>(q.size()) ||
        stanli_constrain(model, q.data(), values.data()) != 0) {
      ++failures;
      std::printf("FAIL constrain for %s\n", fixture);
    } else if (values != expected_values) {
      ++failures;
      std::printf("FAIL constrained value order for %s\n", fixture);
      for (size_t i = 0; i < values.size(); ++i)
        if (values[i] != expected_values[i])
          std::printf("  [%zu] got %.17g want %.17g\n", i, values[i],
                      expected_values[i]);
    }
  }
  stanli_model_free(model);
}

// A JSON document of CmdStan's shape for the columns `names` (`m.2.1`) and
// their values, in CSV order: each variable nested with its first index
// outermost, as CmdStan's JSON reader requires of a starting value.
std::string nested_json(const std::vector<std::string>& names,
                        const std::vector<double>& values) {
  struct Var {
    std::vector<int64_t> dims;
    std::vector<double> values;
  };
  std::vector<std::string> order;
  std::map<std::string, Var> vars;
  for (size_t i = 0; i < names.size(); ++i) {
    std::stringstream parts(names[i]);
    std::string base, index;
    std::getline(parts, base, '.');
    if (!vars.count(base)) order.push_back(base);
    Var& v = vars[base];
    for (size_t d = 0; std::getline(parts, index, '.'); ++d) {
      if (v.dims.size() <= d) v.dims.push_back(0);
      v.dims[d] = std::max<int64_t>(v.dims[d], std::stoll(index));
    }
    v.values.push_back(values[i]);
  }
  const std::function<std::string(const Var&, size_t, int64_t, int64_t)> nest =
      [&](const Var& v, size_t d, int64_t at, int64_t stride) {
        char buf[32];
        if (d == v.dims.size()) {
          std::snprintf(buf, sizeof buf, "%.17g", v.values[(size_t)at]);
          return std::string(buf);
        }
        std::string out = "[";
        for (int64_t k = 0; k < v.dims[d]; ++k)
          out += (k ? ", " : "") +
                 nest(v, d + 1, at + k * stride, stride * v.dims[d]);
        return out + "]";
      };
  std::string json = "{";
  for (size_t i = 0; i < order.size(); ++i)
    json +=
        (i ? ", \"" : "\"") + order[i] + "\": " + nest(vars[order[i]], 0, 0, 1);
  return json + "}";
}

// stanli_unconstrain_inits, checked by round trip against the model's own
// forward direction: constrain a free point through stanli_wa_row, feed the
// constrained values back as JSON, and require the original free point.
void expect_unconstrain_inits_round_trip() {
  const std::string mir = slurp("tests/fixtures/initrt.mir");
  const std::string data = slurp("tests/fixtures/initrt.json");
  char err[8192]{};
  stanli_model* model = stanli_model_new_with_opts(mir.c_str(), data.c_str(),
                                                   nullptr, err, sizeof err);
  if (model == nullptr) {
    ++failures;
    std::printf("FAIL initrt construction: %s\n", err);
    return;
  }

  const int64_t n = stanli_n_unconstrained(model);
  std::vector<double> q((size_t)n, 0.0);
  for (int64_t i = 0; i < n; ++i)
    q[(size_t)i] = 0.1 + 0.05 * (double)(i % 7) - 0.15 * (double)(i % 3);

  // The constrained parameters, in the CSV order the JSON document mirrors.
  const int64_t n_cols = stanli_wa_n_columns(model);
  std::vector<double> row((size_t)n_cols, 0.0);
  if (stanli_wa_row(model, q.data(), row.data()) != 0) {
    ++failures;
    std::printf("FAIL initrt write_array\n");
    stanli_model_free(model);
    return;
  }

  // Rebuild the document from the CSV names, which carry each parameter's
  // shape in their indices.
  std::vector<std::string> names;
  for (int64_t i = 0; i < n_cols; ++i)
    names.emplace_back(stanli_wa_column_name(model, i));
  names.resize(std::min(names.size(), row.size()));
  const std::string json = nested_json(names, row);

  std::vector<double> back((size_t)n, 0.0);
  if (abi9_unconstrain_inits(model, json.c_str(), back.data(), err,
                             sizeof err) != 0) {
    ++failures;
    std::printf("FAIL stanli_unconstrain_inits: %s\n", err);
    stanli_model_free(model);
    return;
  }
  for (int64_t i = 0; i < n; ++i) {
    if (!(std::abs(back[(size_t)i] - q[(size_t)i]) < 1e-9)) {
      ++failures;
      std::printf(
          "FAIL stanli_unconstrain_inits round trip at %lld: %.17g "
          "want %.17g\n",
          (long long)i, back[(size_t)i], q[(size_t)i]);
      break;
    }
  }

  // A document missing a parameter is refused by name.
  if (abi9_unconstrain_inits(model, "{\"mu\": 0}", back.data(), err,
                             sizeof err) == 0) {
    ++failures;
    std::printf(
        "FAIL stanli_unconstrain_inits accepted an incomplete "
        "document\n");
  } else if (std::string(err).find("sigma") == std::string::npos) {
    ++failures;
    std::printf(
        "FAIL incomplete document did not name a missing parameter: "
        "%s\n",
        err);
  }

  // Unknown keys are not silently discarded: the public contract requires
  // the error to name the value the model does not declare.
  std::string unknown = json;
  unknown.insert(unknown.size() - 1, ", \"not_a_parameter\": 1");
  if (abi9_unconstrain_inits(model, unknown.c_str(), back.data(), err,
                             sizeof err) == 0) {
    ++failures;
    std::printf("FAIL stanli_unconstrain_inits accepted an unknown name\n");
  } else if (std::string(err).find("not_a_parameter") == std::string::npos) {
    ++failures;
    std::printf("FAIL unknown init error did not name its key: %s\n", err);
  }
  stanli_model_free(model);
}

void expect_parameterless_unconstrain() {
  const std::string mir = slurp("tests/fixtures/view_gq_data_matrix.mir");
  char err[8192]{};
  stanli_model* model = stanli_model_new_with_opts(
      mir.c_str(), R"({"M":[[1,2,3],[4,5,6]]})", nullptr, err, sizeof err);
  if (model == nullptr) {
    ++failures;
    std::printf("FAIL parameterless model construction: %s\n", err);
    return;
  }
  double unused = 0.0;
  if (stanli_n_unconstrained(model) != 0 ||
      abi9_unconstrain_inits(model, "{}", &unused, err, sizeof err) != 0) {
    ++failures;
    std::printf("FAIL parameterless unconstrain: %s\n", err);
  }
  stanli_model_free(model);
}

// A model with no parameters has empty draw rows, so every row copy in the
// samplers has a null source. UBSan traps memcpy from null even at size 0.
void expect_parameterless_sampling() {
  const std::string mir = slurp("tests/fixtures/view_gq_data_matrix.mir");
  char err[8192]{};
  stanli_model* model = stanli_model_new_with_opts(
      mir.c_str(), R"({"M":[[1,2,3],[4,5,6]]})", nullptr, err, sizeof err);
  if (model == nullptr) {
    ++failures;
    std::printf("FAIL parameterless sampling model: %s\n", err);
    return;
  }
  double lp = 1.0;
  expect_true("parameterless grad",
              abi9_grad(model, nullptr, &lp, nullptr) == 0 && lp == 0.0);
  stanli_sample_opts opts;
  stanli_sample_opts_init(&opts);
  opts.seed = 621;
  opts.chains = 2;
  opts.warmup = 5;
  opts.samples = 5;
  expect_true(
      "parameterless multi-chain sampling",
      abi9_sample_multi_metric(model, &opts, nullptr, 0, nullptr, nullptr,
                               nullptr, nullptr, nullptr, nullptr, nullptr,
                               nullptr, nullptr, err, sizeof err) == 0);
  expect_true("parameterless NUTS stream",
              abi9_sample_stream_stats_init(model, 621, 5, 5, 0.8, nullptr,
                                            nullptr, nullptr, nullptr, nullptr,
                                            err, sizeof err) == 0);
  expect_true("parameterless WALNUTS stream",
              abi9_sample_walnuts_stats_init(model, 621, 1, 5, 5, 0.0, 2.0,
                                             nullptr, nullptr, nullptr, nullptr,
                                             nullptr, err, sizeof err) == 0);
  stanli_model_free(model);
}

void expect_invalid_data_rejected() {
  const std::string mir = slurp("tests/fixtures/newtrans.mir");
  char err[8192]{};
  stanli_model* model = stanli_model_new_with_opts(
      mir.c_str(), R"({"m":0.3,"s":-1})", nullptr, err, sizeof err);
  if (model != nullptr) {
    ++failures;
    std::printf("FAIL C API accepted data below its declared bound\n");
    stanli_model_free(model);
  } else if (std::string(err).find("s") == std::string::npos) {
    ++failures;
    std::printf("FAIL C API data-bound error did not name s: %s\n", err);
  }
}

void expect_runtime_bound_rejected() {
  const std::string mir = slurp("tests/fixtures/data_and_tp_checks.mir");
  char err[8192]{};
  stanli_model* model = stanli_model_new_with_opts(
      mir.c_str(),
      R"({"d":0,"raw":0,"N":1,"M":1,"lo":[-10],"R":1,"C":1,"BR":1,"BC":1,"matrix_lo":[[-10]]})",
      nullptr, err, sizeof err);
  if (model == nullptr) {
    ++failures;
    std::printf("FAIL C API bound-check model construction: %s\n", err);
    return;
  }

  double q = -1.0;
  double lp = 0.0;
  double grad = 0.0;
  if (abi9_grad(model, &q, &lp, &grad) != 1 ||
      lp != -std::numeric_limits<double>::infinity()) {
    ++failures;
    std::printf("FAIL C API gradient accepted transformed value below bound\n");
  }

  const int64_t ncol = stanli_wa_n_columns(model);
  std::vector<double> row((size_t)ncol);
  if (ncol <= 0 || stanli_wa_row(model, &q, row.data()) == 0) {
    ++failures;
    std::printf(
        "FAIL C API write_array accepted transformed value below bound\n");
  }
  stanli_model_free(model);
}

// The C API reads data through the same shape check as CmdStan: a 3x2
// matrix given as two rows of three is rejected, with the variable and both
// shapes in the message.
void expect_transposed_data_rejected() {
  const std::string mir = slurp("tests/fixtures/gqconst.mir");
  char err[8192]{};
  stanli_model* model = stanli_model_new_with_opts(
      mir.c_str(), R"({"rectangular":[[1,2,3],[4,5,6]]})", nullptr, err,
      sizeof err);
  if (model != nullptr) {
    ++failures;
    std::printf("FAIL C API accepted a transposed matrix\n");
    stanli_model_free(model);
    return;
  }
  if (std::strstr(err,
                  "variable name=rectangular; position=0; dims "
                  "declared=(3,2); dims found=(2,3)") == nullptr) {
    ++failures;
    std::printf("FAIL C API shape error: %s\n", err);
  }
}

void expect_compiled_scalar_rng() {
  const std::string mir = slurp("tests/fixtures/gq_scalar_rng.mir");
  char err[8192]{};
  stanli_model* model =
      stanli_model_new_with_opts(mir.c_str(), "{}", nullptr, err, sizeof err);
  if (model == nullptr) {
    ++failures;
    std::printf("FAIL C API scalar RNG construction: %s\n", err);
    return;
  }
  const int64_t n = stanli_wa_n_columns(model);
  if (n != 9) {
    ++failures;
    std::printf("FAIL C API scalar RNG columns: got %lld want 9\n",
                static_cast<long long>(n));
    stanli_model_free(model);
    return;
  }
  const double q[1] = {0.25};
  std::vector<double> first((size_t)n), second((size_t)n), reseeded((size_t)n),
      other_chain((size_t)n);
  abi9_wa_seed(model, 77);
  const int r1 = stanli_wa_row(model, q, first.data());
  const int r2 = stanli_wa_row(model, q, second.data());
  abi9_wa_seed(model, 77);
  const int r3 = stanli_wa_row(model, q, reseeded.data());
  abi9_wa_seed_chain(model, 77, 9);
  const int r4 = stanli_wa_row(model, q, other_chain.data());
  if (r1 != 0 || r2 != 0 || r3 != 0 || r4 != 0 || first != reseeded ||
      first == second || first == other_chain) {
    ++failures;
    std::printf("FAIL C API scalar RNG stream/reseed/chain ownership\n");
  }
  stanli_model_free(model);
}

// n * k wraps to a few elements in int64_t arithmetic; buffers of that
// wrapped size must not pass for an n by k low-rank factor.
void expect_whiten_width_overflow_refused() {
  const std::string mir = slurp("tests/fixtures/es.mir");
  const std::string data = slurp("tests/fixtures/eight_schools.json");
  char err[8192]{};
  stanli_model* model = stanli_model_new_with_opts(mir.c_str(), data.c_str(),
                                                   nullptr, err, sizeof err);
  if (model == nullptr) {
    ++failures;
    std::printf("FAIL C API whiten construction: %s\n", err);
    return;
  }
  const int64_t n = stanli_n_unconstrained(model);
  const int64_t k = (int64_t)(UINT64_MAX / (uint64_t)n + 1);
  std::vector<double> ones((size_t)n, 1.0);
  std::vector<int64_t> perm((size_t)n), col_ptr((size_t)n + 1);
  for (int64_t i = 0; i <= n; ++i) {
    if (i < n) perm[(size_t)i] = i;
    col_ptr[(size_t)i] = i;
  }
  err[0] = '\0';
  stanli_model* w = abi9_model_whiten_lowrank(
      model, ones.data(), n, perm.data(), col_ptr.data(), perm.data(),
      ones.data(), n, k, ones.data(), ones.data(), ones.data(), err,
      sizeof err);
  expect_true(std::string("an overflowing whiten width is refused: ") + err,
              w == nullptr && std::strstr(err, "too large") != nullptr);
  stanli_model_free(w);
  stanli_model_free(model);

  // With n = 1, n * k fits and only k * k overflows.
  const int64_t one_col[] = {0, 1}, one_row[] = {0};
  const double one_value[] = {2.0}, u[] = {0.5};
  stanli_sparse_factor* f = stanli_sparse_factor_new(
      1, one_col, one_row, one_value, nullptr, err, sizeof err);
  expect_true(std::string("a 1 by 1 sparse factor: ") + err, f != nullptr);
  if (f == nullptr) return;
  double c = 0, b = 0, wk = 0;
  err[0] = '\0';
  const int rc = stanli_sparse_factor_lowrank(f, int64_t{1} << 32, u, &c, &b,
                                              &wk, err, sizeof err);
  expect_true(std::string("an overflowing sparse width is refused: ") + err,
              rc != 0 && std::strstr(err, "too large") != nullptr);
  stanli_sparse_factor_free(f);
}

// Pathfinder across the ABI: draws, the per-draw log densities, the
// summary block, and the per-iterate callback that lets a caller animate
// the climb. The statistics are test_pathfinder's job; what this pins is
// that the shipped boundary hands all of it back.
void expect_pathfinder() {
  const std::string mir = slurp("tests/fixtures/es.mir");
  const std::string data = slurp("tests/fixtures/eight_schools.json");
  char err[8192]{};
  stanli_model* model = stanli_model_new_with_opts(mir.c_str(), data.c_str(),
                                                   nullptr, err, sizeof err);
  if (model == nullptr) {
    ++failures;
    std::printf("FAIL C API pathfinder construction: %s\n", err);
    return;
  }
  const int64_t n = stanli_n_unconstrained(model);
  const int64_t width = stanli_n_output_columns(model);
  const int num_draws = 200;
  std::vector<double> draws((size_t)(num_draws * width));
  std::vector<double> lp(num_draws), lp_approx(num_draws);
  double summary[STANLI_N_PATHFINDER_SUMMARY]{};
  std::vector<std::pair<int32_t, double>> path;
  const auto on_iter = [](int32_t iter, double value, void* user) {
    static_cast<std::vector<std::pair<int32_t, double>>*>(user)->emplace_back(
        iter, value);
  };
  const int rc = abi9_run_pathfinder(model, 4242, 1, num_draws, draws.data(),
                                     lp.data(), lp_approx.data(), summary,
                                     on_iter, &path, err, sizeof err);
  if (rc != 0) {
    ++failures;
    std::printf("FAIL C API pathfinder: %s\n", err);
    stanli_model_free(model);
    return;
  }
  bool all_finite = true;
  for (double v : draws) all_finite &= std::isfinite(v);
  for (double v : lp) all_finite &= std::isfinite(v);
  for (double v : lp_approx) all_finite &= std::isfinite(v);
  if (!all_finite) {
    ++failures;
    std::printf("FAIL C API pathfinder produced nonfinite output\n");
  }
  if (path.size() < 2) {
    ++failures;
    std::printf("FAIL C API pathfinder path: %zu iterates\n", path.size());
  } else if (path[0].first != 0) {
    ++failures;
    std::printf("FAIL C API pathfinder path starts at iterate %d\n",
                path[0].first);
  }
  const double khat = summary[STANLI_PATHFINDER_KHAT];
  const double selected = summary[STANLI_PATHFINDER_SELECTED_ITER];
  if (!std::isfinite(khat) || selected < 0 || selected >= (double)path.size() ||
      !std::isfinite(summary[STANLI_PATHFINDER_SELECTED_ELBO]) ||
      !(summary[STANLI_PATHFINDER_ELAPSED_MS] >= 0)) {
    ++failures;
    std::printf("FAIL C API pathfinder summary: khat %g selected %g\n", khat,
                selected);
  }

  // Repeat with cooperative poll interruption and check determinism of values,
  // path, and summary metadata.
  {
    std::vector<double> values((size_t)(num_draws * width), 0.0);
    double summary_v[STANLI_N_PATHFINDER_SUMMARY]{};
    std::vector<std::pair<int32_t, double>> path_v;
    int interrupted = -1;
    const int rc_v = abi9_run_pathfinder_values_with_poll(
        model, 4242, 1, num_draws, values.data(), nullptr, nullptr, summary_v,
        on_iter, &path_v, nullptr, nullptr, &interrupted, err, sizeof err);
    expect_true(std::string("pathfinder_values_with_poll: ") + err,
                rc_v == 0 && interrupted == 0);
    expect_true("pathfinder_values_with_poll values match", values == draws);
    expect_true("pathfinder_values_with_poll path matches", path_v == path);
    expect_true("pathfinder_values_with_poll summary matches",
                summary_v[STANLI_PATHFINDER_KHAT] == khat &&
                    summary_v[STANLI_PATHFINDER_SELECTED_ITER] == selected &&
                    summary_v[STANLI_PATHFINDER_SELECTED_ELBO] ==
                        summary[STANLI_PATHFINDER_SELECTED_ELBO]);

    double summary_np[STANLI_N_PATHFINDER_SUMMARY]{};
    const int rc_np = abi9_run_pathfinder_values_with_poll(
        model, 4242, 1, num_draws, values.data(), nullptr, nullptr, summary_np,
        nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
    expect_true("pathfinder without path cb matches selected_iter/elbo",
                rc_np == 0 &&
                    summary_np[STANLI_PATHFINDER_SELECTED_ITER] == selected &&
                    summary_np[STANLI_PATHFINDER_SELECTED_ELBO] ==
                        summary[STANLI_PATHFINDER_SELECTED_ELBO]);

    if (stanli_has_embedded_stanc()) {
      char* mir1 = abi9_stan_to_mir_with_opts(
          "parameters { real x; } model { x ~ normal(0, 1); }", nullptr, 0, err,
          sizeof err);
      expect_true("pathfinder 1d compile", mir1 != nullptr);
      if (mir1 != nullptr) {
        stanli_model* m1 =
            stanli_model_new_with_opts(mir1, "{}", nullptr, err, sizeof err);
        stanli_string_free(mir1);
        expect_true("pathfinder 1d model", m1 != nullptr);
        if (m1 != nullptr) {
          std::vector<double> vals1(30);
          double s_with[STANLI_N_PATHFINDER_SUMMARY]{};
          double s_without[STANLI_N_PATHFINDER_SUMMARY]{};
          std::vector<std::pair<int32_t, double>> p1;
          const int r1 = abi9_run_pathfinder_values_with_poll(
              m1, 1, 1, 30, vals1.data(), nullptr, nullptr, s_with, on_iter,
              &p1, nullptr, nullptr, nullptr, err, sizeof err);
          const int r2 = abi9_run_pathfinder_values_with_poll(
              m1, 1, 1, 30, vals1.data(), nullptr, nullptr, s_without, nullptr,
              nullptr, nullptr, nullptr, nullptr, err, sizeof err);
          const double sel1 = s_with[STANLI_PATHFINDER_SELECTED_ITER];
          expect_true("pathfinder 1d selected_iter invariant with/without path",
                      r1 == 0 && r2 == 0 &&
                          sel1 == s_without[STANLI_PATHFINDER_SELECTED_ITER] &&
                          sel1 >= 0 && sel1 < (double)p1.size() &&
                          s_with[STANLI_PATHFINDER_SELECTED_ELBO] ==
                              s_without[STANLI_PATHFINDER_SELECTED_ELBO]);
          stanli_model_free(m1);
        }
      }
    }

    int poll_calls = 0;
    const auto stop_now = [](void* user) -> int {
      ++(*static_cast<int*>(user));
      return 1;
    };
    interrupted = 0;
    const int rc_i = abi9_run_pathfinder_values_with_poll(
        model, 4242, 1, num_draws, values.data(), nullptr, nullptr, summary_v,
        nullptr, nullptr, stop_now, &poll_calls, &interrupted, err, sizeof err);
    expect_true("pathfinder_values_with_poll interrupts cleanly",
                rc_i == 0 && interrupted == 1 && poll_calls >= 1);

    // Cooperative poll is also checked between output rows during
    // materialization.
    struct RowPollState {
      int calls = 0;
      int interrupt_after = std::numeric_limits<int>::max();
    };
    RowPollState rps;
    const auto count_poll = [](void* user) -> int {
      auto* st = static_cast<RowPollState*>(user);
      return ++st->calls > st->interrupt_after ? 1 : 0;
    };
    interrupted = -1;
    const int rc_cnt = abi9_run_pathfinder_values_with_poll(
        model, 4242, 1, num_draws, values.data(), nullptr, nullptr, summary_v,
        nullptr, nullptr, count_poll, &rps, &interrupted, err, sizeof err);
    expect_true("pathfinder_values_with_poll polls per output row",
                rc_cnt == 0 && interrupted == 0 && rps.calls > num_draws);
    rps = {0, std::max(1, rps.calls - num_draws / 2)};
    interrupted = 0;
    std::fill(values.begin(), values.end(), -999.0);
    const int rc_mid = abi9_run_pathfinder_values_with_poll(
        model, 4242, 1, num_draws, values.data(), nullptr, nullptr, summary_v,
        nullptr, nullptr, count_poll, &rps, &interrupted, err, sizeof err);
    expect_true("pathfinder_values_with_poll interrupts during row loop",
                rc_mid == 0 && interrupted == 1 && values.back() == -999.0);
  }
  if (stanli_has_embedded_stanc()) {
    const std::string gq_stan = R"(
      parameters { real mu; }
      model { mu ~ normal(0, 1); }
      generated quantities { real y_rep = normal_rng(mu, 1); }
    )";
    char cerr[8192]{};
    auto* gq_model = abi9_model_new_from_stan(gq_stan.c_str(), "{}", nullptr,
                                              cerr, sizeof cerr);
    expect_true(std::string("pathfinder gq model compiled: ") + cerr,
                gq_model != nullptr);
    if (gq_model != nullptr) {
      const int64_t gwidth = stanli_n_output_columns(gq_model);
      std::vector<double> gvals((size_t)(20 * gwidth), 0.0);
      std::vector<double> gvals2((size_t)(20 * gwidth), 0.0);
      expect_true("pathfinder gq baseline",
                  abi9_run_pathfinder(gq_model, 17, 2, 20, gvals.data(),
                                      nullptr, nullptr, nullptr, nullptr,
                                      nullptr, cerr, sizeof cerr) == 0);
      expect_true("pathfinder gq repeat",
                  abi9_run_pathfinder_values_with_poll(
                      gq_model, 17, 2, 20, gvals2.data(), nullptr, nullptr,
                      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                      cerr, sizeof cerr) == 0);
      expect_true("pathfinder gq values reproduce", gvals == gvals2);
      bool gq_finite = true;
      for (double v : gvals) gq_finite &= std::isfinite(v);
      expect_true("pathfinder gq values finite", gq_finite);
      stanli_model_free(gq_model);
    }

    const std::string rej_stan = R"(
      parameters { real mu; }
      model { mu ~ normal(0, 1); }
      generated quantities { real<lower=0> bad = -1.0; }
    )";
    auto* rej_model = abi9_model_new_from_stan(rej_stan.c_str(), "{}", nullptr,
                                               cerr, sizeof cerr);
    expect_true(std::string("pathfinder rej gq model compiled: ") + cerr,
                rej_model != nullptr);
    if (rej_model != nullptr) {
      const int64_t rwidth = stanli_n_output_columns(rej_model);
      std::vector<double> rvals((size_t)(10 * rwidth), 0.0);
      expect_true("pathfinder rejected write_array succeeds with NaN rows",
                  abi9_run_pathfinder_values_with_poll(
                      rej_model, 17, 1, 10, rvals.data(), nullptr, nullptr,
                      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                      cerr, sizeof cerr) == 0);
      bool all_nan = true;
      for (double v : rvals) all_nan &= std::isnan(v);
      expect_true("pathfinder rejected write_array filled NaN", all_nan);
      stanli_model_free(rej_model);
    }
  }

  // Pathfinder-as-initialization is a distinct additive boundary: one
  // chain-major unconstrained row per requested chain, reproducible from the
  // sampling seed and not a change to stanli_sample_opts.
  std::vector<double> inits((size_t)(3 * n));
  std::vector<double> repeated(inits.size());
  std::vector<double> changed(inits.size());
  path.clear();
  const int init_rc =
      abi9_pathfinder_inits(model, 1729, 1, 3, 1000, 25, 5, 2.0, inits.data(),
                            on_iter, &path, err, sizeof err);
  const int repeated_rc =
      abi9_pathfinder_inits(model, 1729, 1, 3, 1000, 25, 5, 2.0,
                            repeated.data(), nullptr, nullptr, err, sizeof err);
  const int changed_rc =
      abi9_pathfinder_inits(model, 1730, 1, 3, 1000, 25, 5, 2.0, changed.data(),
                            nullptr, nullptr, err, sizeof err);
  expect_true("C API Pathfinder inits succeed",
              init_rc == 0 && repeated_rc == 0 && changed_rc == 0);
  expect_true("C API Pathfinder inits expose progress", !path.empty());
  expect_true("C API Pathfinder inits reproduce", inits == repeated);
  expect_true("C API Pathfinder init seed changes output", inits != changed);
  expect_true("C API Pathfinder gives chains distinct starts",
              !std::equal(inits.begin(), inits.begin() + n, inits.begin() + n));

  err[0] = '\0';
  const int invalid = abi9_pathfinder_inits(
      model, 1, 1, 3, 1000, 25, 5, std::numeric_limits<double>::quiet_NaN(),
      inits.data(), nullptr, nullptr, err, sizeof err);
  expect_true("C API Pathfinder init rejects invalid settings",
              invalid != 0 &&
                  std::string(err).find("init_radius") != std::string::npos);

  stanli_pathfinder_init_opts pf_init;
  stanli_pathfinder_init_opts_init(&pf_init);
  expect_true("C API Pathfinder init opts defaults match CmdStan",
              pf_init.num_iterations == 1000 && pf_init.num_elbo_draws == 25 &&
                  pf_init.history_size == 5 && pf_init.init_radius == 2.0);
  err[0] = '\0';
  expect_true(
      "C API Pathfinder init opts default passes check",
      stanli_pathfinder_init_opts_check(&pf_init, err, sizeof err) == 0);
  pf_init.num_iterations = 0;
  err[0] = '\0';
  expect_true(
      "C API Pathfinder init opts rejects num_iterations < 1",
      stanli_pathfinder_init_opts_check(&pf_init, err, sizeof err) != 0 &&
          std::string(err).find("num_iterations") != std::string::npos);
  stanli_pathfinder_init_opts_init(&pf_init);
  pf_init.init_radius = -1.0;
  err[0] = '\0';
  expect_true(
      "C API Pathfinder init opts rejects negative init_radius",
      stanli_pathfinder_init_opts_check(&pf_init, err, sizeof err) != 0 &&
          std::string(err).find("init_radius") != std::string::npos);
  stanli_model_free(model);
}

struct ProgressCapture {
  std::thread::id caller;
  bool caller_thread = true;
  std::vector<std::array<int64_t, 6>> events;
};

void capture_progress(int32_t chain_id, int64_t iteration, int64_t total,
                      int32_t warmup, int64_t n_divergent,
                      int64_t n_max_treedepth, void* user) {
  auto* capture = static_cast<ProgressCapture*>(user);
  capture->caller_thread =
      capture->caller_thread && std::this_thread::get_id() == capture->caller;
  capture->events.push_back(
      {chain_id, iteration, total, warmup, n_divergent, n_max_treedepth});
}

// Answers stop only after the chains have had time to finish: a sampler
// that starts them before asking has nothing left to interrupt.
int poll_stop_after_pause(void* user) {
  ++*static_cast<int*>(user);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  return 1;
}

int poll_keep_going(void* user) {
  ++*static_cast<int*>(user);
  return 0;
}

// The interruptible entry point is the progress sampler plus a poll: a stop
// answer ends the run cleanly with the flag set, and a run whose poll never
// stops it produces the same bytes as the plain sampler.
void expect_interruptible_sampling() {
  const std::string mir = slurp("tests/fixtures/gqconst.mir");
  const char* data = R"({"rectangular":[[1,4],[2,5],[3,6]]})";
  char err[8192]{};
  stanli_model* model =
      stanli_model_new_with_opts(mir.c_str(), data, nullptr, err, sizeof err);
  expect_true("interruptible sampling model builds", model != nullptr);
  if (model == nullptr) return;
  stanli_sample_opts opts;
  stanli_sample_opts_init(&opts);
  opts.seed = 7;
  opts.chains = 2;
  opts.warmup = 40;
  opts.samples = 40;
  const int64_t n = stanli_n_unconstrained(model);
  const int64_t rows = stanli_n_stored_draws(&opts);
  const size_t n_draws = (size_t)(opts.chains * rows * n);
  const size_t n_stats = (size_t)(opts.chains * rows * STANLI_N_SAMPLER_COLS);
  for (int threads : {1, 2}) {
    opts.num_threads = threads;
    const std::string mode = threads == 1 ? " (sequential)" : " (threaded)";
    std::vector<double> draws(n_draws, -1.0);
    std::vector<double> stats(n_stats, -1.0);
    stanli_sample_report reports[2];
    for (auto& r_ : reports) stanli_sample_report_init(&r_);
    int polls = 0;
    int interrupted = -1;
    err[0] = '\0';
    int rc = abi9_sample_multi_metric(model, &opts, nullptr, 0, draws.data(),
                                      stats.data(), nullptr, nullptr, nullptr,
                                      poll_stop_after_pause, &polls,
                                      &interrupted, reports, err, sizeof err);
    expect_true("a stop answer ends sampling cleanly" + mode,
                rc == 0 && interrupted == 1 && polls >= 1);
    expect_true("a stop before the first transition stores nothing" + mode,
                std::all_of(draws.begin(), draws.end(),
                            [](double x) { return x == -1.0; }) &&
                    std::all_of(stats.begin(), stats.end(),
                                [](double x) { return x == -1.0; }));

    std::vector<double> plain_draws(n_draws), plain_stats(n_stats);
    stanli_sample_report plain_reports[2];
    for (auto& r_ : plain_reports) stanli_sample_report_init(&r_);
    rc = abi9_sample_multi_metric(model, &opts, nullptr, 0, plain_draws.data(),
                                  plain_stats.data(), nullptr, nullptr, nullptr,
                                  nullptr, nullptr, nullptr, plain_reports, err,
                                  sizeof err);
    expect_true("plain sampling succeeds" + mode, rc == 0);
    polls = 0;
    interrupted = -1;
    rc = abi9_sample_multi_metric(model, &opts, nullptr, 0, draws.data(),
                                  stats.data(), nullptr, nullptr, nullptr,
                                  poll_keep_going, &polls, &interrupted,
                                  reports, err, sizeof err);
    expect_true(
        "a poll that never stops is observational" + mode,
        rc == 0 && interrupted == 0 && polls >= 1 && draws == plain_draws &&
            stats == plain_stats &&
            reports[0].n_divergent == plain_reports[0].n_divergent &&
            reports[1].n_max_treedepth == plain_reports[1].n_max_treedepth);
  }
  stanli_model_free(model);
}

// Full-output sampling consumes the live chain RNG. Only RNG-free outputs
// agree with a parameter-only run followed by standalone generated quantities.
void expect_in_worker_write_array_on(const char* label, stanli_model* model,
                                     bool random = false) {
  stanli_sample_opts opts;
  stanli_sample_opts_init(&opts);
  opts.seed = 7;
  opts.chains = 2;
  opts.warmup = 20;
  opts.samples = 20;
  const int64_t n = stanli_n_unconstrained(model);
  const int64_t rows = stanli_n_stored_draws(&opts);
  const int64_t wa = stanli_wa_n_columns(model);
  const int64_t width = wa > 0 ? wa : stanli_n_constrained(model);
  const size_t n_draws = (size_t)(opts.chains * rows * n);
  const size_t n_stats = (size_t)(opts.chains * rows * STANLI_N_SAMPLER_COLS);
  const size_t n_values = (size_t)(opts.chains * rows * width);
  char err[8192]{};
  std::vector<double> serial_draws, serial_stats, serial_values;
  for (int threads : {1, 2}) {
    opts.num_threads = threads;
    const std::string mode = std::string(" [") + label +
                             (threads == 1 ? " sequential]" : " threaded]");

    std::vector<double> want_draws(n_draws), want_stats(n_stats);
    stanli_sample_report want_reports[2];
    for (auto& r_ : want_reports) stanli_sample_report_init(&r_);
    err[0] = '\0';
    int rc = abi9_sample_multi_metric(
        model, &opts, nullptr, 0, want_draws.data(), want_stats.data(), nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, want_reports, err,
        sizeof err);
    expect_true("post-hoc reference run succeeds" + mode, rc == 0);

    std::vector<double> want_values(n_values);
    std::vector<double> row((size_t)width);
    bool reference_ok = true;
    for (int64_t c = 0; c < opts.chains; ++c) {
      if (wa > 0) abi9_wa_seed_chain(model, opts.seed, (uint32_t)(1 + c));
      for (int64_t i = 0; i < rows; ++i) {
        const double* q = want_draws.data() + (c * rows + i) * n;
        const int wrc = wa > 0 ? stanli_wa_row(model, q, row.data())
                               : stanli_constrain(model, q, row.data());
        if (wrc != 0) reference_ok = false;
        std::copy(row.begin(), row.end(),
                  want_values.begin() + (size_t)((c * rows + i) * width));
      }
    }
    expect_true("post-hoc write_array succeeds" + mode, reference_ok);

    std::vector<double> draws(n_draws, -1.0), stats(n_stats, -1.0);
    std::vector<double> values(n_values, -1.0);
    stanli_sample_report reports[2];
    for (auto& r_ : reports) stanli_sample_report_init(&r_);
    int interrupted = -1;
    err[0] = '\0';
    rc = abi9_sample_multi_metric(model, &opts, nullptr, 0, draws.data(),
                                  stats.data(), values.data(), nullptr, nullptr,
                                  nullptr, nullptr, &interrupted, reports, err,
                                  sizeof err);
    expect_true("in-worker write_array sampling succeeds" + mode,
                rc == 0 && interrupted == 0);
    expect_true("live RNG changes only random-output trajectories" + mode,
                random ? draws != want_draws && stats != want_stats
                       : draws == want_draws && stats == want_stats);
    expect_true("only RNG-free output agrees with the post-hoc loop" + mode,
                (values != want_values) == random);
    if (threads == 1) {
      serial_draws = draws;
      serial_stats = stats;
      serial_values = values;
    } else {
      expect_true("serial and parallel full-output runs agree" + mode,
                  draws == serial_draws && stats == serial_stats &&
                      values == serial_values);
    }

    std::vector<double> null_draws(n_draws, -1.0), null_stats(n_stats, -1.0);
    err[0] = '\0';
    rc = abi9_sample_multi_metric(
        model, &opts, nullptr, 0, null_draws.data(), null_stats.data(), nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, reports, err, sizeof err);
    expect_true(
        "a null values buffer skips generated quantities" + mode,
        rc == 0 && null_draws == want_draws && null_stats == want_stats);
  }
}

void expect_in_worker_write_array() {
  char err[8192]{};
  stanli_model* graph = stanli_model_new_with_opts(
      slurp("tests/fixtures/gqconst.mir").c_str(),
      R"({"rectangular":[[1,4],[2,5],[3,6]]})", nullptr, err, sizeof err);
  expect_true("in-worker write_array graph model builds", graph != nullptr);
  if (graph != nullptr) {
    expect_in_worker_write_array_on("graph", graph);
    stanli_model_free(graph);
  }

  const std::string interp_mir = slurp("tests/fixtures/cat_rng_outcome.mir");
  err[0] = '\0';
  stanli_model* interp = stanli_model_new_with_opts(
      interp_mir.c_str(), R"({"K":3,"y":2,"ys":[3,1,3]})", nullptr, err,
      sizeof err);
  expect_true("in-worker write_array interpreted model builds",
              interp != nullptr);
  if (interp != nullptr) {
    expect_in_worker_write_array_on("interpreted", interp, true);
    stanli_model_free(interp);
  }

  stanli_model* random = stanli_model_new_with_opts(
      slurp("tests/fixtures/gq_scalar_rng.mir").c_str(), "{}", nullptr, err,
      sizeof err);
  expect_true("random compiled write_array model builds", random != nullptr);
  if (random) {
    expect_in_worker_write_array_on("random graph", random, true);
    stanli_model_free(random);
  }

  err[0] = '\0';
  stanli_model* reject = stanli_model_new_with_opts(
      slurp("tests/fixtures/gq_row_reject.mir").c_str(), "{}", nullptr, err,
      sizeof err);
  expect_true("in-worker write_array reject model builds", reject != nullptr);
  if (reject == nullptr) return;
  expect_true("in-worker write_array reject model has columns",
              stanli_wa_n_columns(reject) > 0);
  stanli_sample_opts opts;
  stanli_sample_opts_init(&opts);
  opts.seed = 7;
  opts.chains = 1;
  opts.warmup = 20;
  opts.samples = 20;
  const int64_t n = stanli_n_unconstrained(reject);
  const int64_t rows = stanli_n_stored_draws(&opts);
  const int64_t width = stanli_wa_n_columns(reject);
  std::vector<double> draws((size_t)(rows * n));
  std::vector<double> stats((size_t)(rows * STANLI_N_SAMPLER_COLS));
  std::vector<double> values((size_t)(rows * width));
  stanli_sample_report reports[1];
  for (auto& r_ : reports) stanli_sample_report_init(&r_);
  int interrupted = -1;
  err[0] = '\0';
  const int rc = abi9_sample_multi_metric(
      reject, &opts, nullptr, 0, draws.data(), stats.data(), values.data(),
      nullptr, nullptr, nullptr, nullptr, &interrupted, reports, err,
      sizeof err);
  expect_true("a rejected output row does not stop the chain",
              rc == 0 && interrupted == 0 &&
                  std::all_of(draws.begin(), draws.end(),
                              [](double x) { return std::isfinite(x); }) &&
                  std::all_of(stats.begin(), stats.end(),
                              [](double x) { return std::isfinite(x); }) &&
                  std::any_of(values.begin(), values.end(),
                              [](double x) { return std::isnan(x); }));
  stanli_model_free(reject);
}

// The additive progress entry point must be the old sampler plus observation:
// same bytes, caller-thread callbacks, exact refresh schedule and reports.
void expect_sampling_progress() {
  const std::string mir = slurp("tests/fixtures/gqconst.mir");
  const char* data = R"({"rectangular":[[1,4],[2,5],[3,6]]})";
  char err[8192]{};
  stanli_model* quiet =
      stanli_model_new_with_opts(mir.c_str(), data, nullptr, err, sizeof err);
  stanli_model* observed =
      stanli_model_new_with_opts(mir.c_str(), data, nullptr, err, sizeof err);
  if (quiet == nullptr || observed == nullptr) {
    ++failures;
    std::printf("FAIL C API progress model construction: %s\n", err);
    if (quiet) stanli_model_free(quiet);
    if (observed) stanli_model_free(observed);
    return;
  }

  stanli_sample_opts opts;
  stanli_sample_opts_init(&opts);
  opts.seed = 230;
  opts.chains = 2;
  opts.warmup = 4;
  opts.samples = 3;
  opts.init_radius = 0.0;
  opts.num_threads = 2;
  const int64_t n = stanli_n_unconstrained(quiet);
  const int64_t rows = stanli_n_stored_draws(&opts);
  std::vector<double> quiet_draws((size_t)(opts.chains * rows * n));
  std::vector<double> quiet_stats(
      (size_t)(opts.chains * rows * STANLI_N_SAMPLER_COLS));
  std::vector<double> observed_draws(quiet_draws.size());
  std::vector<double> observed_stats(quiet_stats.size());

  const int quiet_failed = abi9_sample_multi_metric(
      quiet, &opts, nullptr, 0, quiet_draws.data(), quiet_stats.data(), nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
  ProgressCapture capture{std::this_thread::get_id()};
  std::vector<stanli_sample_report> reports((size_t)opts.chains);
  for (auto& r : reports) stanli_sample_report_init(&r);
  const int observed_failed = abi9_sample_multi_metric(
      observed, &opts, nullptr, 2, observed_draws.data(), observed_stats.data(),
      nullptr, capture_progress, &capture, nullptr, nullptr, nullptr,
      reports.data(), err, sizeof err);
  expect_true("C API progress runs succeed",
              quiet_failed == 0 && observed_failed == 0);
  expect_true("C API progress leaves draws bitwise unchanged",
              quiet_draws == observed_draws);
  expect_true("C API progress leaves stats bitwise unchanged",
              quiet_stats == observed_stats);
  expect_true("C API progress callback uses the caller thread",
              capture.caller_thread);

  const std::vector<int64_t> wanted{1, 2, 4, 5, 6, 7};
  for (int chain = 1; chain <= opts.chains; ++chain) {
    std::vector<int64_t> got;
    for (const auto& event : capture.events) {
      if (event[0] != chain) continue;
      got.push_back(event[1]);
      expect_true("C API progress total is stable", event[2] == 7);
      expect_true("C API progress phase matches the boundary",
                  (event[1] <= opts.warmup) == (event[3] != 0));
    }
    expect_true(
        "C API progress refresh sequence for chain " + std::to_string(chain),
        got == wanted);
    const auto& report = reports[(size_t)(chain - 1)];
    expect_true("C API reports nonnegative timings",
                report.warmup_seconds >= 0.0 && report.sampling_seconds >= 0.0);
    expect_true("C API reports bounded problem counts",
                report.n_divergent >= 0 && report.n_divergent <= opts.samples &&
                    report.n_max_treedepth >= 0 &&
                    report.n_max_treedepth <= opts.samples);
  }

  ProgressCapture rejected{std::this_thread::get_id()};
  err[0] = '\0';
  const int negative = abi9_sample_multi_metric(
      observed, &opts, nullptr, -1, observed_draws.data(),
      observed_stats.data(), nullptr, capture_progress, &rejected, nullptr,
      nullptr, nullptr, reports.data(), err, sizeof err);
  expect_true("C API rejects negative refresh",
              negative != 0 &&
                  std::string(err).find("refresh") != std::string::npos &&
                  rejected.events.empty());

  stanli_model_free(quiet);
  stanli_model_free(observed);
}

// Progress carries each chain's running post-warmup divergence and
// max-treedepth counts, ending at the report's totals. A fixed step size of 5
// diverges on this model; depth 1 saturates every tree.
void expect_sampling_progress_counts() {
  const std::string mir = slurp("tests/fixtures/gqconst.mir");
  const char* data = R"({"rectangular":[[1,4],[2,5],[3,6]]})";
  for (const bool diverging : {true, false}) {
    const std::string label = diverging ? "divergent" : "saturating";
    char err[8192]{};
    stanli_model* quiet =
        stanli_model_new_with_opts(mir.c_str(), data, nullptr, err, sizeof err);
    stanli_model* observed =
        stanli_model_new_with_opts(mir.c_str(), data, nullptr, err, sizeof err);
    if (quiet == nullptr || observed == nullptr) {
      ++failures;
      std::printf("FAIL C API progress counts model construction: %s\n", err);
      if (quiet) stanli_model_free(quiet);
      if (observed) stanli_model_free(observed);
      return;
    }
    stanli_sample_opts opts;
    stanli_sample_opts_init(&opts);
    opts.seed = 552;
    opts.chains = 2;
    opts.warmup = 20;
    opts.samples = 40;
    opts.num_threads = 2;
    stanli_metric_opts mo;
    stanli_metric_opts_init(&mo);
    if (diverging) {
      mo.adapt_engaged = 0;
      mo.step_size = 5.0;
    } else {
      opts.max_depth = 1;
    }
    const int64_t n = stanli_n_unconstrained(quiet);
    const int64_t rows = stanli_n_stored_draws(&opts);
    std::vector<double> quiet_draws((size_t)(opts.chains * rows * n));
    std::vector<double> quiet_stats(
        (size_t)(opts.chains * rows * STANLI_N_SAMPLER_COLS));
    std::vector<double> draws(quiet_draws.size());
    std::vector<double> stats(quiet_stats.size());
    const int quiet_failed = abi9_sample_multi_metric(
        quiet, &opts, &mo, 0, quiet_draws.data(), quiet_stats.data(), nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
    ProgressCapture capture{std::this_thread::get_id()};
    std::vector<stanli_sample_report> reports((size_t)opts.chains);
    for (auto& r : reports) stanli_sample_report_init(&r);
    const int failed = abi9_sample_multi_metric(
        observed, &opts, &mo, 1, draws.data(), stats.data(), nullptr,
        capture_progress, &capture, nullptr, nullptr, nullptr, reports.data(),
        err, sizeof err);
    expect_true("C API " + label + " progress runs succeed",
                quiet_failed == 0 && failed == 0);
    expect_true("C API " + label + " progress leaves draws and stats unchanged",
                quiet_draws == draws && quiet_stats == stats);
    for (int chain = 1; chain <= opts.chains; ++chain) {
      bool warmup_zero = true;
      const std::array<int64_t, 6>* last = nullptr;
      for (const auto& event : capture.events) {
        if (event[0] != chain) continue;
        if (event[3] != 0)
          warmup_zero = warmup_zero && event[4] == 0 && event[5] == 0;
        last = &event;
      }
      const auto& report = reports[(size_t)(chain - 1)];
      const std::string which = " for chain " + std::to_string(chain);
      expect_true("C API " + label + " warmup progress counts are zero" + which,
                  warmup_zero);
      expect_true(
          "C API " + label + " final progress counts equal the report" + which,
          last != nullptr && (*last)[3] == 0 &&
              (*last)[4] == report.n_divergent &&
              (*last)[5] == report.n_max_treedepth);
      expect_true(
          "C API " + label + " run has post-warmup problems" + which,
          diverging ? report.n_divergent > 0 : report.n_max_treedepth > 0);
    }
    stanli_model_free(quiet);
    stanli_model_free(observed);
  }
}

struct PrintThreadCapture {
  std::thread::id caller;
  size_t caller_prints = 0;
  size_t worker_prints = 0;
};

// BridgeStan's process-wide print callback has no user-data argument. The
// runtime serializes calls, and sampling joins all workers before we inspect
// or reset this capture.
PrintThreadCapture print_thread_capture;

void capture_print_thread(const char*, size_t) {
  if (std::this_thread::get_id() == print_thread_capture.caller)
    ++print_thread_capture.caller_prints;
  else
    ++print_thread_capture.worker_prints;
}

// Explicit inits must still dispatch sampling to the worker pool and return
// the bytes of the sequential run. Observe model evaluation through the
// public print callback: progress is marshalled to the caller, and its event
// order cannot prove concurrency (a fast chain may finish before another
// worker starts).
void expect_inits_run_in_parallel() {
  if (!stanli_thread_safe()) return;
  const std::string mir = slurp("tests/fixtures/rejectprint.mir");
  const char* data = R"({"N":3,"lim":1.0})";
  char err[8192]{};
  stanli_model* model =
      stanli_model_new_with_opts(mir.c_str(), data, nullptr, err, sizeof err);
  expect_true("per-chain inits model builds", model != nullptr);
  if (model == nullptr) return;
  stanli_sample_opts opts;
  stanli_sample_opts_init(&opts);
  opts.seed = 31;
  opts.chains = 4;
  opts.warmup = 100;
  opts.samples = 100;
  const int64_t n = stanli_n_unconstrained(model);
  const int64_t rows = stanli_n_stored_draws(&opts);
  std::vector<double> rows_init((size_t)(opts.chains * n));
  for (size_t i = 0; i < rows_init.size(); ++i) rows_init[i] = 0.25 * (double)i;
  std::vector<double> shared_init((size_t)(opts.chains * n), 0.5);
  const std::vector<double>* cases[] = {&rows_init, &shared_init};
  const char* labels[] = {"one row per chain", "one vector for every chain"};
  char* print_error = nullptr;
  const int print_rc =
      bs_set_print_callback(capture_print_thread, &print_error);
  expect_true("install sampling print callback", print_rc == 0);
  bs_free_error_msg(print_error);
  if (print_rc != 0) {
    stanli_model_free(model);
    return;
  }
  for (int k = 0; k < 2; ++k) {
    opts.inits = cases[k]->data();
    std::vector<double> serial_draws((size_t)(opts.chains * rows * n));
    std::vector<double> serial_stats(
        (size_t)(opts.chains * rows * STANLI_N_SAMPLER_COLS));
    opts.num_threads = 1;
    print_thread_capture = {std::this_thread::get_id()};
    int rc = abi9_sample_multi_metric(
        model, &opts, nullptr, 0, serial_draws.data(), serial_stats.data(),
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, err,
        sizeof err);
    expect_true(std::string("sequential run with inits succeeds: ") + labels[k],
                rc == 0);
    expect_true(
        std::string("sequential inits evaluate on the caller: ") + labels[k],
        print_thread_capture.caller_prints > 0 &&
            print_thread_capture.worker_prints == 0);

    std::vector<double> draws(serial_draws.size());
    std::vector<double> stats(serial_stats.size());
    ProgressCapture capture{std::this_thread::get_id()};
    opts.num_threads = opts.chains;
    print_thread_capture = {std::this_thread::get_id()};
    rc = abi9_sample_multi_metric(model, &opts, nullptr, 1, draws.data(),
                                  stats.data(), nullptr, capture_progress,
                                  &capture, nullptr, nullptr, nullptr, nullptr,
                                  err, sizeof err);
    expect_true(std::string("threaded run with inits succeeds: ") + labels[k],
                rc == 0);
    expect_true(
        std::string("threaded inits draws match sequential: ") + labels[k],
        draws == serial_draws && stats == serial_stats);
    expect_true(
        std::string(
            "threaded inits progress covers every transition on caller: ") +
            labels[k],
        capture.caller_thread &&
            capture.events.size() ==
                (size_t)(opts.chains * (opts.warmup + opts.samples)));

    expect_true(std::string("threaded inits evaluate on workers: ") + labels[k],
                print_thread_capture.caller_prints == 0 &&
                    print_thread_capture.worker_prints > 0);
  }
  print_error = nullptr;
  expect_true("restore sampling print callback",
              bs_set_print_callback(nullptr, &print_error) == 0);
  bs_free_error_msg(print_error);
  stanli_model_free(model);
}

struct MessageCapture {
  std::vector<std::string> messages;
};

MessageCapture* active_message_capture = nullptr;

void collect_print(const char* text, size_t len) {
  if (active_message_capture != nullptr)
    active_message_capture->messages.emplace_back(text, len);
}

void collect_message(MessageCapture& capture,
                     const std::function<void()>& run) {
  char* error = nullptr;
  active_message_capture = &capture;
  const int rc = bs_set_print_callback(collect_print, &error);
  bs_free_error_msg(error);
  expect_true("install message collector", rc == 0);
  try {
    run();
  } catch (...) {
    bs_set_print_callback(nullptr, &error);
    bs_free_error_msg(error);
    active_message_capture = nullptr;
    throw;
  }
  bs_set_print_callback(nullptr, &error);
  bs_free_error_msg(error);
  active_message_capture = nullptr;
}

size_t count_containing(const MessageCapture& capture,
                        const std::string& needle) {
  size_t n = 0;
  for (const auto& m : capture.messages)
    if (m.find(needle) != std::string::npos) ++n;
  return n;
}

void expect_sampling_messages() {
  const std::string mir = slurp("tests/fixtures/sample_reject.mir");
  char err[8192]{};
  stanli_model_opts model_opts;
  stanli_model_opts_init(&model_opts);
  stanli_model* model = stanli_model_new_with_opts(
      mir.c_str(), "{\"y\":0.5,\"cutoff\":0}", &model_opts, err, sizeof err);
  expect_true("sampling messages model builds", model != nullptr);
  if (model == nullptr) return;
  stanli_sample_opts opts;
  stanli_sample_opts_init(&opts);
  opts.seed = 7;
  opts.chains = 2;
  opts.warmup = 300;
  opts.samples = 300;
  opts.num_threads = 1;
  const int64_t n = stanli_n_unconstrained(model);
  const int64_t rows = stanli_n_stored_draws(&opts);
  std::vector<double> draws((size_t)(opts.chains * rows * n));
  std::vector<double> stats(
      (size_t)(opts.chains * rows * STANLI_N_SAMPLER_COLS));
  const auto run = [&](int refresh) {
    ProgressCapture progress{std::this_thread::get_id()};
    return abi9_sample_multi_metric(
        model, &opts, nullptr, refresh, draws.data(), stats.data(), nullptr,
        refresh > 0 ? capture_progress : nullptr, &progress, nullptr, nullptr,
        nullptr, nullptr, err, sizeof err);
  };

  MessageCapture quiet;
  int rc = 1;
  collect_message(quiet, [&] { rc = run(0); });
  expect_true("quiet run succeeds", rc == 0);
  // As in CmdStan, refresh controls only the progress lines: rejection
  // notices and adaptation warnings are printed either way.
  expect_true("refresh 0 still reports rejected proposals",
              !quiet.messages.empty());
  const std::vector<double> quiet_draws = draws;

  MessageCapture loud;
  collect_message(loud, [&] { rc = run(100); });
  expect_true("refresh changes no sampler message",
              loud.messages == quiet.messages);
  expect_true("refresh run succeeds", rc == 0);
  expect_true("messages leave the draws bitwise unchanged",
              draws == quiet_draws);
  const std::string header =
      "Informational Message: The current Metropolis proposal is about to be "
      "rejected because of the following issue:";
  expect_true("rejected proposals are reported", !loud.messages.empty());
  expect_true("every report is one block per transition",
              count_containing(loud, header) == loud.messages.size());
  for (const auto& m : loud.messages) {
    if (m.rfind("Chain [1] ", 0) != 0 && m.rfind("Chain [2] ", 0) != 0) {
      expect_true("report starts with its chain: " + m, false);
      break;
    }
  }
  expect_true("report names the reject text",
              count_containing(loud, "mu must be >= 0, found mu = ") ==
                  loud.messages.size());
  expect_true("report carries CmdStan's closing note",
              count_containing(loud,
                               "If this warning occurs sporadically, such as "
                               "for highly constrained variable types like "
                               "covariance matrices, then the sampler is "
                               "fine,\nChain [") +
                      count_containing(
                          loud,
                          "but if this warning occurs often then your model "
                          "may be either severely ill-conditioned or "
                          "misspecified.") >
                  0);
  expect_true("both chains report",
              count_containing(loud, "Chain [1] Informational") > 0 &&
                  count_containing(loud, "Chain [2] Informational") > 0);
  for (const auto& m : loud.messages)
    for (size_t at = m.find("Chain ["); at != std::string::npos;
         at = m.find("Chain [", at + 1))
      if (at != 0 && m[at - 1] != '\n') {
        expect_true("prefix only at line starts", false);
        break;
      }

  if (stanli_thread_safe()) {
    opts.num_threads = 2;
    MessageCapture threaded;
    collect_message(threaded, [&] { rc = run(100); });
    expect_true("threaded refresh run succeeds", rc == 0);
    expect_true("threaded blocks stay whole",
                count_containing(threaded, header) == threaded.messages.size());
    expect_true("threaded run matches sequential draws", draws == quiet_draws);
    opts.num_threads = 1;
  }

  stanli_model_free(model);

  if (!stanli_thread_safe()) return;
  model_opts.threads_per_chain = 2;
  model = stanli_model_new_with_opts(mir.c_str(), "{\"y\":0.5,\"cutoff\":0}",
                                     &model_opts, err, sizeof err);
  expect_true("threaded model builds", model != nullptr);
  if (model == nullptr) return;
  MessageCapture note;
  collect_message(note, [&] { rc = run(100); });
  expect_true("threads note run succeeds", rc == 0);
  expect_true(
      "unused threads_per_chain is noted once per call",
      count_containing(note,
                       "Note: threads_per_chain = 2 has no effect on this "
                       "model, which has no reduce_sum call to run in "
                       "parallel.") == 1);
  MessageCapture note_quiet;
  collect_message(note_quiet, [&] { rc = run(0); });
  expect_true("refresh 0 prints no threads note",
              count_containing(note_quiet, "threads_per_chain") == 0);
  stanli_model_free(model);
}

std::string take_messages() {
  char* raw = stanli_take_messages();
  if (raw == nullptr) return {};
  std::string text(raw);
  stanli_string_free(raw);
  return text;
}

size_t count_substring(const std::string& text, const std::string& needle) {
  size_t n = 0;
  for (size_t at = text.find(needle); at != std::string::npos;
       at = text.find(needle, at + needle.size()))
    ++n;
  return n;
}

void expect_captured_messages() {
  expect_true("nothing is waiting before capture starts",
              stanli_take_messages() == nullptr);
  stanli_capture_messages(1);
  char err[8192]{};

  const std::string print_mir = slurp("tests/fixtures/rejectprint.mir");
  stanli_model* printer = stanli_model_new_with_opts(
      print_mir.c_str(), R"({"N":3,"lim":1.0})", nullptr, err, sizeof err);
  expect_true("capture: print model builds", printer != nullptr);
  if (printer == nullptr) {
    stanli_capture_messages(0);
    return;
  }
  expect_eq("transformed data print is held, not written", take_messages(),
            "compiled with N = 3\n");
  expect_true("taking empties the queue", stanli_take_messages() == nullptr);

  std::vector<double> q((size_t)stanli_n_unconstrained(printer), 0.25);
  std::vector<double> grad(q.size());
  double lp = 0;
  expect_true("capture: gradient succeeds",
              abi9_grad(printer, q.data(), &lp, grad.data()) == 0);
  expect_eq("model print is held", take_messages(),
            "drawing at x = 0.25 v = [0.25,0.25]\n");

  stanli_sample_opts opts;
  stanli_sample_opts_init(&opts);
  opts.seed = 5;
  opts.chains = 4;
  opts.warmup = 20;
  opts.samples = 20;
  opts.num_threads = stanli_thread_safe() ? 4 : 1;
  const int64_t n = stanli_n_unconstrained(printer);
  const int64_t rows = stanli_n_stored_draws(&opts);
  std::vector<double> draws((size_t)(opts.chains * rows * n));
  int polls = 0;
  std::string seen_during_poll;
  struct PollState {
    int* polls;
    std::string* seen;
  } state{&polls, &seen_during_poll};
  auto poll = [](void* user) -> int {
    auto* st = static_cast<PollState*>(user);
    ++*st->polls;
    *st->seen += take_messages();
    return 0;
  };
  int rc = abi9_sample_multi_metric(printer, &opts, nullptr, 0, draws.data(),
                                    nullptr, nullptr, nullptr, nullptr, poll,
                                    &state, nullptr, nullptr, err, sizeof err);
  expect_true("capture: threaded sample succeeds", rc == 0);
  const std::string sampled = seen_during_poll + take_messages();
  const size_t lines = count_substring(sampled, "\n");
  // Each line is one whole print or one line of a sampler notice.
  bool whole = count_substring(sampled, "drawing at x = ") > 0;
  std::istringstream sampled_lines(sampled);
  for (std::string line; std::getline(sampled_lines, line);)
    whole = whole && (line.empty() || line.rfind("Chain [", 0) == 0 ||
                      (line.rfind("drawing at x = ", 0) == 0 &&
                       count_substring(line, "drawing") == 1));
  expect_true("every chain's prints arrive whole", lines > 0 && whole);
  expect_true("held text ends on a line boundary",
              !sampled.empty() && sampled.back() == '\n');
  stanli_model_free(printer);

  const std::string reject_mir = slurp("tests/fixtures/sample_reject.mir");
  stanli_model* rejecting = stanli_model_new_with_opts(
      reject_mir.c_str(), "{\"y\":0.5,\"cutoff\":0}", nullptr, err, sizeof err);
  expect_true("capture: rejecting model builds", rejecting != nullptr);
  if (rejecting != nullptr) {
    opts.warmup = 300;
    opts.samples = 300;
    std::vector<double> d((size_t)(opts.chains * stanli_n_stored_draws(&opts) *
                                   stanli_n_unconstrained(rejecting)));
    rc = abi9_sample_multi_metric(rejecting, &opts, nullptr, 100, d.data(),
                                  nullptr, nullptr, nullptr, nullptr, nullptr,
                                  nullptr, nullptr, nullptr, err, sizeof err);
    expect_true("capture: refresh run succeeds", rc == 0);
    const std::string notices = take_messages();
    expect_true(
        "sampler notices are held with their chain",
        notices.find("Chain [1] Informational Message") != std::string::npos &&
            notices.find("Chain [4] Informational Message") !=
                std::string::npos);
    stanli_model_free(rejecting);
  }

  stanli_capture_messages(0);
  expect_true("nothing is left over", stanli_take_messages() == nullptr);
}

void expect_scoped_message_queues() {
  expect_true("null queue take returns null",
              stanli_message_queue_take(nullptr) == nullptr);
  stanli_message_queue_free(nullptr);

  auto take_q = [](stanli_message_queue* q) -> std::string {
    char* raw = stanli_message_queue_take(q);
    if (raw == nullptr) return {};
    std::string text(raw);
    stanli_string_free(raw);
    return text;
  };

  // Nesting and restoration on a single thread.
  {
    stanli_message_queue* q1 = stanli_message_queue_new();
    stanli_message_queue* q2 = stanli_message_queue_new();
    expect_true("scoped queue new succeeds", q1 != nullptr && q2 != nullptr);
    const std::string print_mir = slurp("tests/fixtures/rejectprint.mir");
    char err[8192]{};

    expect_true("install q1 returns null prev",
                stanli_set_thread_message_queue(q1) == nullptr);
    expect_true("install q2 returns q1 prev",
                stanli_set_thread_message_queue(q2) == q1);
    stanli_model* m2 = stanli_model_new_with_opts(
        print_mir.c_str(), R"({"N":2,"lim":1.0})", nullptr, err, sizeof err);
    expect_true("nested q2 model builds", m2 != nullptr);
    expect_eq("nested q2 receives print", take_q(q2), "compiled with N = 2\n");
    expect_true("outer q1 untouched while q2 active", take_q(q1).empty());
    stanli_model_free(m2);

    expect_true("restore q1 returns q2 prev",
                stanli_set_thread_message_queue(q1) == q2);
    stanli_model* m1 = stanli_model_new_with_opts(
        print_mir.c_str(), R"({"N":1,"lim":1.0})", nullptr, err, sizeof err);
    expect_true("restored q1 model builds", m1 != nullptr);
    expect_eq("restored q1 receives print", take_q(q1),
              "compiled with N = 1\n");
    expect_true("q2 untouched after restore", take_q(q2).empty());
    stanli_model_free(m1);

    expect_true("uninstall q1 returns q1",
                stanli_set_thread_message_queue(nullptr) == q1);
    stanli_message_queue_free(q2);
    stanli_message_queue_free(q1);
  }

  // Concurrent multi-thread isolation: two threads with independent
  // stanli_message_queue instances (each running multi-chain sampling) plus a
  // third unscoped thread routed through BridgeStan's bs_set_print_callback.
  if (stanli_thread_safe()) {
    static std::mutex bs_mu;
    static std::string bs_seen;
    {
      std::lock_guard<std::mutex> lock(bs_mu);
      bs_seen.clear();
    }
    auto bs_cb = [](const char* text, size_t len) {
      std::lock_guard<std::mutex> lock(bs_mu);
      bs_seen.append(text, len);
      bs_seen += '\n';
    };
    char* bs_err = nullptr;
    expect_true("scoped concurrent: bs_set_print_callback installs",
                bs_set_print_callback(bs_cb, &bs_err) == 0);
    if (bs_err) bs_free_error_msg(bs_err);

    const std::string print_mir = slurp("tests/fixtures/rejectprint.mir");
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::string seen_a, seen_b;
    bool ok_a = false, ok_b = false, ok_c = false;

    auto run_scoped = [&](int n_val, double q_val, int seed,
                          std::string* out_seen, bool* out_ok) {
      stanli_message_queue* q = stanli_message_queue_new();
      stanli_message_queue* prev = stanli_set_thread_message_queue(q);
      char err[8192]{};
      const std::string data =
          "{\"N\":" + std::to_string(n_val) + ",\"lim\":1.0}";
      ready.fetch_add(1, std::memory_order_release);
      while (!go.load(std::memory_order_acquire)) std::this_thread::yield();

      stanli_model* m = stanli_model_new_with_opts(
          print_mir.c_str(), data.c_str(), nullptr, err, sizeof err);
      bool ok = (m != nullptr) && (prev == nullptr);
      if (m != nullptr) {
        std::vector<double> x((size_t)stanli_n_unconstrained(m), q_val);
        std::vector<double> g(x.size());
        double lp = 0;
        ok = ok && abi9_grad(m, x.data(), &lp, g.data()) == 0;
        *out_seen += take_q(q);

        stanli_sample_opts opts;
        stanli_sample_opts_init(&opts);
        opts.seed = seed;
        opts.chains = 4;
        opts.warmup = 15;
        opts.samples = 15;
        opts.num_threads = 2;
        const int64_t n = stanli_n_unconstrained(m);
        const int64_t rows = stanli_n_stored_draws(&opts);
        std::vector<double> draws((size_t)(opts.chains * rows * n));
        struct PollCtx {
          stanli_message_queue* q;
          std::string* seen;
        } pctx{q, out_seen};
        auto poll = [](void* u) -> int {
          auto* c = static_cast<PollCtx*>(u);
          if (char* raw = stanli_message_queue_take(c->q)) {
            *c->seen += raw;
            stanli_string_free(raw);
          }
          return 0;
        };
        const int rc = abi9_sample_multi_metric(
            m, &opts, nullptr, 0, draws.data(), nullptr, nullptr, nullptr,
            nullptr, poll, &pctx, nullptr, nullptr, err, sizeof err);
        ok = ok && (rc == 0);
        stanli_model_free(m);
      }
      stanli_set_thread_message_queue(prev);
      *out_seen += take_q(q);
      stanli_message_queue_free(q);
      *out_ok = ok;
    };

    std::thread ta(run_scoped, 3, 0.25, 11, &seen_a, &ok_a);
    std::thread tb(run_scoped, 5, -0.75, 22, &seen_b, &ok_b);
    std::thread tc([&] {
      char err[8192]{};
      ready.fetch_add(1, std::memory_order_release);
      while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
      stanli_model* m = stanli_model_new_with_opts(
          print_mir.c_str(), R"({"N":7,"lim":1.0})", nullptr, err, sizeof err);
      bool ok = (m != nullptr);
      if (m != nullptr) {
        std::vector<double> x((size_t)stanli_n_unconstrained(m), 1.5);
        std::vector<double> g(x.size());
        double lp = 0;
        ok = ok && abi9_grad(m, x.data(), &lp, g.data()) == 0;
        stanli_model_free(m);
      }
      ok_c = ok;
    });

    while (ready.load(std::memory_order_acquire) < 3) std::this_thread::yield();
    go.store(true, std::memory_order_release);
    ta.join();
    tb.join();
    tc.join();

    bs_err = nullptr;
    expect_true("scoped concurrent: bs_set_print_callback clears",
                bs_set_print_callback(nullptr, &bs_err) == 0);
    if (bs_err) bs_free_error_msg(bs_err);

    expect_true("scoped concurrent: all threads succeeded",
                ok_a && ok_b && ok_c);
    expect_true("scoped concurrent: thread A got only A prints",
                seen_a.find("compiled with N = 3\n") != std::string::npos &&
                    seen_a.find("drawing at x = 0.25 v = [0.25,0.25]\n") !=
                        std::string::npos &&
                    seen_a.find("N = 5") == std::string::npos &&
                    seen_a.find("N = 7") == std::string::npos);
    expect_true("scoped concurrent: thread B got only B prints",
                seen_b.find("compiled with N = 5\n") != std::string::npos &&
                    seen_b.find("drawing at x = -0.75 v = [-0.75,-0.75]\n") !=
                        std::string::npos &&
                    seen_b.find("N = 3") == std::string::npos &&
                    seen_b.find("N = 7") == std::string::npos);
    std::string bs_copy;
    {
      std::lock_guard<std::mutex> lock(bs_mu);
      bs_copy = bs_seen;
    }
    expect_true(
        "scoped concurrent: BridgeStan callback got only unscoped C prints",
        bs_copy.find("compiled with N = 7\n") != std::string::npos &&
            bs_copy.find("drawing at x = 1.5 v = [1.5,1.5]\n") !=
                std::string::npos &&
            bs_copy.find("N = 3") == std::string::npos &&
            bs_copy.find("N = 5") == std::string::npos);
    expect_true("scoped concurrent: global capture queue stayed empty",
                stanli_take_messages() == nullptr);
  }

  // Concurrent reduce_sum with parallel worker teams: prints inside
  // partial_sum on ParForTeam workers must route only to their caller's queue.
  if (stanli_thread_safe() && stanli_has_embedded_stanc()) {
    const std::string code_a = R"(
      functions {
        real psum(array[] real y, int start, int end, real mu) {
          print("RS_TAG_A ", start);
          return normal_lpdf(y | mu, 1);
        }
      }
      data { int<lower=1> N; array[N] real y; }
      parameters { real mu; }
      model {
        mu ~ std_normal();
        target += reduce_sum(psum, y, 2, mu);
      }
    )";
    const std::string code_b = R"(
      functions {
        real psum(array[] real y, int start, int end, real mu) {
          print("RS_TAG_B ", start);
          return normal_lpdf(y | mu, 1);
        }
      }
      data { int<lower=1> N; array[N] real y; }
      parameters { real mu; }
      model {
        mu ~ std_normal();
        target += reduce_sum(psum, y, 2, mu);
      }
    )";
    const char* data = R"({"N":8,"y":[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8]})";
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::string seen_a, seen_b;
    bool ok_a = false, ok_b = false;

    auto run_rs = [&](const std::string& code, int seed, std::string* out_seen,
                      bool* out_ok) {
      stanli_message_queue* q = stanli_message_queue_new();
      stanli_message_queue* prev = stanli_set_thread_message_queue(q);
      char err[8192]{};
      stanli_model_opts mopts;
      stanli_model_opts_init(&mopts);
      mopts.threads_per_chain = 2;
      stanli_model* m =
          abi9_model_new_from_stan(code.c_str(), data, &mopts, err, sizeof err);
      ready.fetch_add(1, std::memory_order_release);
      while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
      bool ok = (m != nullptr);
      if (m != nullptr) {
        double x = 0.5, lp = 0.0, g = 0.0;
        ok = ok && abi9_grad(m, &x, &lp, &g) == 0;
        stanli_sample_opts opts;
        stanli_sample_opts_init(&opts);
        opts.seed = seed;
        opts.chains = 2;
        opts.warmup = 10;
        opts.samples = 10;
        opts.num_threads = 2;
        std::vector<double> draws(
            (size_t)(opts.chains * stanli_n_stored_draws(&opts)));
        const int rc = abi9_sample_multi_metric(
            m, &opts, nullptr, 0, draws.data(), nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
        ok = ok && (rc == 0);
        stanli_model_free(m);
      }
      stanli_set_thread_message_queue(prev);
      *out_seen = take_q(q);
      stanli_message_queue_free(q);
      *out_ok = ok;
    };

    std::thread ta(run_rs, code_a, 31, &seen_a, &ok_a);
    std::thread tb(run_rs, code_b, 42, &seen_b, &ok_b);
    while (ready.load(std::memory_order_acquire) < 2) std::this_thread::yield();
    go.store(true, std::memory_order_release);
    ta.join();
    tb.join();

    expect_true("scoped reduce_sum: both threads succeeded", ok_a && ok_b);
    expect_true("scoped reduce_sum: thread A got only RS_TAG_A",
                count_substring(seen_a, "RS_TAG_A ") > 0 &&
                    count_substring(seen_a, "RS_TAG_B ") == 0);
    expect_true("scoped reduce_sum: thread B got only RS_TAG_B",
                count_substring(seen_b, "RS_TAG_B ") > 0 &&
                    count_substring(seen_b, "RS_TAG_A ") == 0);
  }

  // Freeing an installed inner queue atomically restores the outer queue even
  // if the caller did not pop first, and freeing a top-level installed queue
  // restores nullptr cleanly.
  {
    stanli_message_queue* outer = stanli_message_queue_new();
    stanli_message_queue* inner = stanli_message_queue_new();
    stanli_message_queue* base = stanli_set_thread_message_queue(outer);
    stanli_message_queue* prev = stanli_set_thread_message_queue(inner);
    expect_true("free_restores_outer: prev is outer", prev == outer);
    stanli_message_queue_free(inner);
    stanli_message_queue* cur = stanli_set_thread_message_queue(base);
    expect_true("free_restores_outer: restored outer", cur == outer);
    stanli_message_queue_free(outer);

    stanli_message_queue* stray = stanli_message_queue_new();
    stanli_set_thread_message_queue(stray);
    stanli_message_queue_free(stray);
    stanli_message_queue* after_free = stanli_set_thread_message_queue(base);
    expect_true("queue_free detaches installed TLS pointer",
                after_free == nullptr);

    // Deep nesting (> 32) restores exact outer queue on free without limit.
    constexpr int kDeep = 40;
    std::vector<stanli_message_queue*> chain(kDeep, nullptr);
    for (int i = 0; i < kDeep; ++i) {
      chain[i] = stanli_message_queue_new();
      stanli_set_thread_message_queue(chain[i]);
    }
    stanli_message_queue_free(chain[kDeep - 1]);
    chain[kDeep - 1] = nullptr;
    for (int i = kDeep - 2; i >= 0; --i) {
      stanli_message_queue* popped =
          stanli_set_thread_message_queue(i > 0 ? chain[i - 1] : base);
      expect_true("deep nesting restored exact outer queue",
                  popped == chain[i]);
      stanli_message_queue_free(chain[i]);
    }

    // The first 8 restore entries live inline and deeper ones spill to the
    // heap. Nest to depths on both sides of that boundary, free one queue
    // out of order from the middle of the stack (inside the inline part and,
    // for the deep cases, while entries have spilled), then unwind: every
    // pop must return the exact queue that was installed, skipping the freed
    // one, and end back at base.
    for (int depth : {7, 8, 9, 17}) {
      std::vector<stanli_message_queue*> nest(depth, nullptr);
      for (int i = 0; i < depth; ++i) {
        nest[i] = stanli_message_queue_new();
        stanli_message_queue* was = stanli_set_thread_message_queue(nest[i]);
        expect_true("boundary nesting returned previous queue",
                    was == (i > 0 ? nest[i - 1] : base));
      }
      const int gone = 3;
      stanli_message_queue_free(nest[gone]);
      nest[gone] = nullptr;
      // The freed queue's slot is dropped: unwinding from the top restores
      // each surviving queue, and the one below the freed queue restores
      // past it.
      for (int i = depth - 1; i >= 1; --i) {
        if (i == gone) continue;
        int below = i - 1;
        if (below == gone) --below;
        stanli_message_queue* target = below >= 0 ? nest[below] : base;
        stanli_message_queue* popped = stanli_set_thread_message_queue(target);
        expect_true("boundary unwind restored exact queue", popped == nest[i]);
        stanli_message_queue_free(nest[i]);
        nest[i] = nullptr;
      }
      stanli_message_queue* last = stanli_set_thread_message_queue(base);
      expect_true("boundary unwind reached the bottom queue", last == nest[0]);
      stanli_message_queue_free(nest[0]);
      // A fresh queue installed now restores base: no stale entries remain.
      stanli_message_queue* probe = stanli_message_queue_new();
      stanli_set_thread_message_queue(probe);
      stanli_message_queue_free(probe);
      expect_true("boundary unwind left no stale entries",
                  stanli_set_thread_message_queue(base) == base);
    }

    // Temporarily uninstalling with nullptr then restoring B preserves A when B
    // is later freed while installed.
    stanli_message_queue* qa = stanli_message_queue_new();
    stanli_message_queue* qb = stanli_message_queue_new();
    stanli_set_thread_message_queue(qa);
    stanli_set_thread_message_queue(qb);
    stanli_message_queue* was_b = stanli_set_thread_message_queue(nullptr);
    expect_true("temp uninstall returned B", was_b == qb);
    stanli_set_thread_message_queue(was_b);
    stanli_message_queue_free(qb);
    stanli_message_queue* after_b = stanli_set_thread_message_queue(base);
    expect_true("free B after temp uninstall restored A", after_b == qa);
    stanli_message_queue_free(qa);
  }
}

void expect_sampling_warnings_api() {
  const std::string mir = slurp("tests/fixtures/sample_reject.mir");
  char err[8192]{};
  stanli_model* model = stanli_model_new_with_opts(
      mir.c_str(), "{\"y\":0.5,\"cutoff\":-1e9}", nullptr, err, sizeof err);
  expect_true("warnings model builds", model != nullptr);
  if (model == nullptr) return;
  stanli_sample_opts opts;
  stanli_sample_opts_init(&opts);
  opts.seed = 7;
  opts.chains = 2;
  opts.warmup = 50;
  opts.samples = 50;
  opts.num_threads = 1;
  const int64_t n = stanli_n_unconstrained(model);
  const int64_t rows = stanli_n_stored_draws(&opts);
  std::vector<double> draws((size_t)(opts.chains * rows * n));
  std::vector<double> stats(
      (size_t)(opts.chains * rows * STANLI_N_SAMPLER_COLS));
  std::vector<stanli_sample_report> reports((size_t)opts.chains);
  for (auto& r : reports) stanli_sample_report_init(&r);
  const int rc = abi9_sample_multi_metric(
      model, &opts, nullptr, 0, draws.data(), stats.data(), nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr, reports.data(), err, sizeof err);
  expect_true("warnings run succeeds", rc == 0);
  char text[4096];
  expect_true("a healthy run has nothing to warn about",
              stanli_sampling_warnings(&opts, reports.data(), stats.data(),
                                       text, sizeof text) == 1 &&
                  text[0] == '\0');
  reports[0].n_divergent = 4;
  const int64_t need =
      stanli_sampling_warnings(&opts, reports.data(), stats.data(), nullptr, 0);
  expect_true("the size query reports the text length", need > 1);
  std::vector<char> big((size_t)need);
  stanli_sampling_warnings(&opts, reports.data(), stats.data(), big.data(),
                           big.size());
  expect_true(
      "the text names the divergences",
      std::string(big.data())
              .rfind("Warning: 4 of 100 (4.0%) transitions ended with a "
                     "divergence.\n",
                     0) == 0);
  expect_true("null arguments are refused",
              stanli_sampling_warnings(&opts, nullptr, stats.data(), text,
                                       sizeof text) == 0);
  stanli_model_free(model);
}

// Browser streaming must expose the same diagnostics as the existing
// multi-chain API without changing any draw or callback-visible row.
void expect_streaming_stats() {
  const std::string mir = slurp("tests/fixtures/es.mir");
  const std::string data = slurp("tests/fixtures/es.json");
  char err[8192]{};
  auto* model = stanli_model_new_with_opts(mir.c_str(), data.c_str(), nullptr,
                                           err, sizeof err);
  expect_true("stream stats model", model != nullptr);
  if (!model) return;
  stanli_sample_opts opts;
  stanli_sample_opts_init(&opts);
  opts.seed = 292;
  opts.chains = 1;
  opts.warmup = 100;
  opts.samples = 50;
  const int64_t n = stanli_n_unconstrained(model);
  std::vector<double> reference((size_t)(opts.samples * n));
  std::vector<double> stats((size_t)(opts.samples * STANLI_N_SAMPLER_COLS));
  expect_true("reference sampling",
              abi9_sample_multi_metric(model, &opts, nullptr, 0,
                                       reference.data(), stats.data(), nullptr,
                                       nullptr, nullptr, nullptr, nullptr,
                                       nullptr, nullptr, err, sizeof err) == 0);
  std::vector<double> streamed(reference.size());
  std::vector<double> streamed_stats(stats.size());
  struct Capture {
    int warmup = 0, samples = 0;
    int64_t width;
    const double* draws;
    std::vector<double> observed;
  } capture{0, 0, n, streamed.data(), {}};
  const auto callback = [](int32_t i, int32_t warmup, void* user) {
    auto& c = *static_cast<Capture*>(user);
    if (warmup) {
      ++c.warmup;
    } else {
      ++c.samples;
      c.observed.insert(c.observed.end(), c.draws + i * c.width,
                        c.draws + (i + 1) * c.width);
    }
  };
  expect_true("streaming stats sampling",
              abi9_sample_stream_stats_init(
                  model, opts.seed, opts.warmup, opts.samples, opts.delta,
                  nullptr, streamed.data(), streamed_stats.data(), callback,
                  &capture, err, sizeof err) == 0);
  expect_true("streamed draws match multi-chain bytes", streamed == reference);
  expect_true("streamed stats match multi-chain bytes",
              streamed_stats == stats);
  expect_true("callback sees completed rows", capture.observed == reference);
  expect_true("warmup is excluded from stats",
              capture.warmup == opts.warmup && capture.samples == opts.samples);

  // The browser's additive explicit-init stream is the one-chain multi API,
  // byte for byte. This is the handoff Pathfinder initialization uses.
  std::vector<double> init((size_t)n, 0.0);
  opts.inits = init.data();
  expect_true("explicit-init multi sampling",
              abi9_sample_multi_metric(model, &opts, nullptr, 0,
                                       reference.data(), stats.data(), nullptr,
                                       nullptr, nullptr, nullptr, nullptr,
                                       nullptr, nullptr, err, sizeof err) == 0);
  expect_true("explicit-init streaming sampling",
              abi9_sample_stream_stats_init(
                  model, opts.seed, opts.warmup, opts.samples, opts.delta,
                  init.data(), streamed.data(), streamed_stats.data(), nullptr,
                  nullptr, err, sizeof err) == 0);
  expect_true("explicit-init stream matches multi draws",
              streamed == reference);
  expect_true("explicit-init stream matches multi stats",
              streamed_stats == stats);
  stanli_model_free(model);
}

void expect_walnuts_chain_and_stats() {
  const std::string mir = slurp("tests/fixtures/es.mir");
  const std::string data = slurp("tests/fixtures/es.json");
  char err[8192]{};
  auto* model = stanli_model_new_with_opts(mir.c_str(), data.c_str(), nullptr,
                                           err, sizeof err);
  expect_true("walnuts model", model != nullptr);
  if (!model) return;
  const int warmup = 100, samples = 40;
  const int64_t n = stanli_n_unconstrained(model);
  const size_t len = (size_t)(samples * n);
  const size_t slen = (size_t)(samples * STANLI_N_SAMPLER_COLS);
  std::vector<double> old_draws(len), one(len), two(len), fixed(len);
  std::vector<double> stats(slen), fixed_stats(slen);
  expect_true("walnuts old entry point",
              abi9_sample_walnuts_stream(model, 31, warmup, samples, 0,
                                         old_draws.data(), nullptr, nullptr,
                                         err, sizeof err) == 0);
  expect_true("walnuts chain 1",
              abi9_sample_walnuts_stats_init(
                  model, 31, 1, warmup, samples, 0, 2, nullptr, one.data(),
                  stats.data(), nullptr, nullptr, err, sizeof err) == 0);
  expect_true("walnuts chain 2",
              abi9_sample_walnuts_stats_init(
                  model, 31, 2, warmup, samples, 0, 2, nullptr, two.data(),
                  nullptr, nullptr, nullptr, err, sizeof err) == 0);
  expect_true("old entry point is chain 1", old_draws == one);
  expect_true("chain 2 differs from chain 1", one != two);
  std::vector<double> grad((size_t)n);
  for (int s = 0; s < samples; ++s) {
    const double* row = stats.data() + s * STANLI_N_SAMPLER_COLS;
    double lp = 0;
    abi9_grad(model, one.data() + s * n, &lp, grad.data());
    expect_true(
        "walnuts stats lp__ is the density at the draw " + std::to_string(s),
        row[0] == lp);
    expect_true("walnuts stats stepsize__ positive", row[2] > 0);
    expect_true("walnuts stats accept_stat__ in [0, 1]",
                row[1] >= 0.0 && row[1] <= 1.0);
    expect_true("walnuts stats treedepth__ in [0, 10]",
                row[3] >= 0.0 && row[3] <= 10.0);
    expect_true("walnuts stats n_leapfrog__ >= 1",
                std::isfinite(row[4]) && row[4] >= 1.0);
    expect_true("walnuts stats divergent__ in {0, 1}",
                row[5] == 0.0 || row[5] == 1.0);
    expect_true("walnuts stats energy__ finite", std::isfinite(row[6]));
  }
  std::vector<double> init((size_t)n, 0.25);
  expect_true("walnuts explicit init",
              abi9_sample_walnuts_stats_init(model, 31, 1, warmup, samples, 0,
                                             2, init.data(), fixed.data(),
                                             fixed_stats.data(), nullptr,
                                             nullptr, err, sizeof err) == 0);
  expect_true("explicit init changes the chain", fixed != one);
  expect_true("walnuts rejects chain_id -1",
              abi9_sample_walnuts_stats_init(
                  model, 31, -1, warmup, samples, 0, 2, nullptr, one.data(),
                  nullptr, nullptr, nullptr, err, sizeof err) != 0 &&
                  std::string(err) == "chain_id must be an integer >= 0");
  stanli_model_free(model);
}

void expect_walnuts_values_and_poll() {
  const std::string mir = slurp("tests/fixtures/es.mir");
  const std::string data = slurp("tests/fixtures/es.json");
  char err[8192]{};
  auto* model = stanli_model_new_with_opts(mir.c_str(), data.c_str(), nullptr,
                                           err, sizeof err);
  expect_true("walnuts values model", model != nullptr);
  if (!model) return;
  const int warmup = 40, samples = 25;
  const int64_t n = stanli_n_unconstrained(model);
  const int64_t width = stanli_n_output_columns(model);
  std::vector<double> draws((size_t)(samples * n));
  std::vector<double> expected((size_t)(samples * width));
  expect_true("walnuts values baseline",
              abi9_sample_walnuts_stats_init(
                  model, 31, 1, warmup, samples, 0, 2, nullptr, draws.data(),
                  nullptr, nullptr, nullptr, err, sizeof err) == 0);
  const bool use_wa = stanli_wa_n_columns(model) > 0;
  if (use_wa) abi9_wa_seed_chain(model, 31, 1);
  for (int s = 0; s < samples; ++s) {
    double* row = expected.data() + s * width;
    const int rc = use_wa ? stanli_wa_row(model, draws.data() + s * n, row)
                          : stanli_constrain(model, draws.data() + s * n, row);
    expect_true("walnuts expected row " + std::to_string(s), rc == 0);
  }

  // Every post-warmup row is written into `values` BEFORE `cb` fires, so a
  // streaming consumer reads rows [0, i] without re-entering the handle.
  struct CbState {
    const double* values;
    const double* expected;
    int64_t width;
    int warm_seen = 0;
    int samp_seen = 0;
    bool all_match = true;
  } cb_state{nullptr, expected.data(), width};
  std::vector<double> values((size_t)(samples * width),
                             std::numeric_limits<double>::quiet_NaN());
  cb_state.values = values.data();
  auto cb = [](int32_t i, int32_t wu, void* user) {
    auto* st = static_cast<CbState*>(user);
    if (wu) {
      ++st->warm_seen;
      return;
    }
    ++st->samp_seen;
    for (int64_t j = 0; j < st->width; ++j) {
      const double got = st->values[(int64_t)i * st->width + j];
      const double exp = st->expected[(int64_t)i * st->width + j];
      if (got != exp) st->all_match = false;
    }
  };
  int interrupted = -1;
  expect_true("walnuts values_with_poll succeeds with null draws",
              abi9_sample_walnuts_values_with_poll(
                  model, 31, 1, warmup, samples, 0, 2, nullptr, nullptr,
                  nullptr, values.data(), cb, &cb_state, nullptr, nullptr,
                  &interrupted, err, sizeof err) == 0);
  expect_true("walnuts values_with_poll not interrupted", interrupted == 0);
  expect_true("walnuts values_with_poll warmup callback count",
              cb_state.warm_seen == warmup);
  expect_true("walnuts values_with_poll sample callback count",
              cb_state.samp_seen == samples);
  expect_true("walnuts values written before callback and match baseline",
              cb_state.all_match && values == expected);

  // Without callback, values are still populated.
  std::vector<double> values_nocb((size_t)(samples * width), 0.0);
  expect_true("walnuts values_with_poll without callback",
              abi9_sample_walnuts_values_with_poll(
                  model, 31, 1, warmup, samples, 0, 2, nullptr, nullptr,
                  nullptr, values_nocb.data(), nullptr, nullptr, nullptr,
                  nullptr, nullptr, err, sizeof err) == 0);
  expect_true("walnuts values without callback match", values_nocb == expected);

  // Cooperative poll returning nonzero abandons the run cleanly.
  int poll_calls = 0;
  auto stop_now = [](void* user) -> int {
    ++(*static_cast<int*>(user));
    return 1;
  };
  interrupted = 0;
  expect_true("walnuts values_with_poll interrupts cleanly",
              abi9_sample_walnuts_values_with_poll(
                  model, 31, 1, warmup, samples, 0, 2, nullptr, nullptr,
                  nullptr, values.data(), nullptr, nullptr, stop_now,
                  &poll_calls, &interrupted, err, sizeof err) == 0);
  expect_true("walnuts values_with_poll set interrupted=1", interrupted == 1);
  expect_true("walnuts values_with_poll called poll", poll_calls >= 1);

  // Handle remains usable after cooperative interrupt.
  std::vector<double> after((size_t)(samples * width), 0.0);
  interrupted = -1;
  expect_true("walnuts values_with_poll reusable after interrupt",
              abi9_sample_walnuts_values_with_poll(
                  model, 31, 1, warmup, samples, 0, 2, nullptr, nullptr,
                  nullptr, after.data(), nullptr, nullptr, nullptr, nullptr,
                  &interrupted, err, sizeof err) == 0);
  expect_true("walnuts values_with_poll after interrupt matches",
              interrupted == 0 && after == expected);
  stanli_model_free(model);

  // Generated quantities model: write_array runs before callback with
  // (seed, chain_id) stream.
  if (stanli_has_embedded_stanc()) {
    const std::string gq_stan = R"(
      parameters { real mu; }
      model { mu ~ normal(0, 1); }
      generated quantities { real y_rep = normal_rng(mu, 1); }
    )";
    char cerr[8192]{};
    auto* gq_model = abi9_model_new_from_stan(gq_stan.c_str(), "{}", nullptr,
                                              cerr, sizeof cerr);
    expect_true(std::string("walnuts gq model compiled: ") + cerr,
                gq_model != nullptr);
    if (gq_model != nullptr) {
      const int64_t gn = stanli_n_unconstrained(gq_model);
      const int64_t gwidth = stanli_n_output_columns(gq_model);
      expect_true("walnuts gq model uses write_array",
                  stanli_wa_n_columns(gq_model) > 0);
      std::vector<double> gdraws((size_t)(10 * gn));
      std::vector<double> gexp((size_t)(10 * gwidth));
      expect_true("walnuts gq baseline",
                  abi9_sample_walnuts_stats_init(
                      gq_model, 17, 2, 20, 10, 0, 2, nullptr, gdraws.data(),
                      nullptr, nullptr, nullptr, cerr, sizeof cerr) == 0);
      abi9_wa_seed_chain(gq_model, 17, 2);
      for (int s = 0; s < 10; ++s)
        expect_true("walnuts gq wa_row " + std::to_string(s),
                    stanli_wa_row(gq_model, gdraws.data() + s * gn,
                                  gexp.data() + s * gwidth) == 0);
      std::vector<double> gvals((size_t)(10 * gwidth),
                                std::numeric_limits<double>::quiet_NaN());
      CbState gcb{gvals.data(), gexp.data(), gwidth};
      expect_true("walnuts gq values_with_poll",
                  abi9_sample_walnuts_values_with_poll(
                      gq_model, 17, 2, 20, 10, 0, 2, nullptr, nullptr, nullptr,
                      gvals.data(), cb, &gcb, nullptr, nullptr, nullptr, cerr,
                      sizeof cerr) == 0);
      expect_true("walnuts gq values match write_array before callback",
                  gcb.samp_seen == 10 && gcb.all_match && gvals == gexp);
      stanli_model_free(gq_model);
    }
  }
}

void expect_walnuts_parallel_chains() {
  const std::string mir = slurp("tests/fixtures/es.mir");
  const std::string data = slurp("tests/fixtures/es.json");
  char err[8192]{};
  auto* model = stanli_model_new_with_opts(mir.c_str(), data.c_str(), nullptr,
                                           err, sizeof err);
  expect_true("walnuts parallel model", model != nullptr);
  if (!model) return;

  const int chains = 4, warmup = 60, samples = 30;
  const int64_t n = stanli_n_unconstrained(model);
  const int64_t width = stanli_n_output_columns(model);
  const size_t dlen = (size_t)(chains * samples * n);
  const size_t slen = (size_t)(chains * samples * STANLI_N_SAMPLER_COLS);
  const size_t vlen = (size_t)(chains * samples * width);

  auto run_par = [&](stanli_model* m, int n_threads, std::vector<double>& draws,
                     std::vector<double>& stats, std::vector<double>& values,
                     std::vector<double>& seconds, int refresh,
                     stanli_sample_progress_cb prog, void* prog_user,
                     stanli_sample_poll_cb poll, void* poll_user,
                     int* interrupted) {
    stanli_walnuts_opts wo;
    stanli_walnuts_opts_init(&wo);
    wo.seed = 987;
    wo.chains = chains;
    wo.chain_id = 2;
    wo.warmup = warmup;
    wo.samples = samples;
    wo.num_threads = n_threads;
    wo.refresh = refresh;
    stanli_run_callbacks cb;
    stanli_run_callbacks_init(&cb);
    cb.progress = prog;
    cb.progress_user = prog_user;
    cb.poll = poll;
    cb.poll_user = poll_user;
    cb.interrupted = interrupted;
    err[0] = '\0';
    return stanli_sample_walnuts(m, &wo, draws.data(), stats.data(),
                                 values.data(), seconds.data(), &cb, err,
                                 sizeof err);
  };

  std::vector<double> d1(dlen), s1(slen), v1(vlen), t1((size_t)chains, -1.0);
  std::vector<double> d4(dlen), s4(slen), v4(vlen), t4((size_t)chains, -1.0);
  expect_true("walnuts multi sequential succeeds",
              run_par(model, 1, d1, s1, v1, t1, 0, nullptr, nullptr, nullptr,
                      nullptr, nullptr) == 0);

  struct ProgState {
    std::thread::id main_tid;
    bool all_main = true;
    int seen_mask = 0;
    int count = 0;
  } pstate{std::this_thread::get_id()};
  auto on_prog = [](int32_t cid, int64_t iter, int64_t total, int32_t wu,
                    int64_t, int64_t, void* user) {
    auto* st = static_cast<ProgState*>(user);
    if (std::this_thread::get_id() != st->main_tid) st->all_main = false;
    if (cid >= 2 && cid < 6) st->seen_mask |= (1 << (cid - 2));
    if (iter >= 1 && iter <= total && (wu == 0 || wu == 1)) ++st->count;
  };
  expect_true("walnuts multi parallel succeeds",
              run_par(model, 4, d4, s4, v4, t4, 30, on_prog, &pstate, nullptr,
                      nullptr, nullptr) == 0);
  expect_true("walnuts parallel draws bitwise identical to sequential",
              d1 == d4);
  expect_true("walnuts parallel values bitwise identical to sequential",
              v1 == v4);
  bool stats_match = true;
  for (size_t i = 0; i < (size_t)(chains * samples); ++i) {
    const double* a = s1.data() + i * STANLI_N_SAMPLER_COLS;
    const double* b = s4.data() + i * STANLI_N_SAMPLER_COLS;
    if (std::memcmp(a, b, STANLI_N_SAMPLER_COLS * sizeof(double)) != 0)
      stats_match = false;
  }
  expect_true("walnuts parallel stats bitwise identical to sequential",
              stats_match);
  bool times_ok = true;
  for (int c = 0; c < chains; ++c)
    if (!(t1[(size_t)c] >= 0.0 && std::isfinite(t1[(size_t)c]) &&
          t4[(size_t)c] >= 0.0 && std::isfinite(t4[(size_t)c])))
      times_ok = false;
  expect_true("walnuts chain_seconds populated", times_ok);
  expect_true("walnuts parallel progress runs on main thread for all chains",
              pstate.all_main && pstate.seen_mask == 0xF && pstate.count > 0);

  // Cooperative poll stops parallel WALNUTS cleanly.
  int poll_calls = 0;
  int interrupted = 0;
  auto stop_now = [](void* user) -> int {
    ++(*static_cast<int*>(user));
    return 1;
  };
  expect_true("walnuts parallel poll interrupts cleanly",
              run_par(model, 4, d4, s4, v4, t4, 0, nullptr, nullptr, stop_now,
                      &poll_calls, &interrupted) == 0);
  expect_true("walnuts parallel poll set interrupted=1",
              interrupted == 1 && poll_calls >= 1);

  // Validation of new multi-chain options (standalone checker and sampler).
  {
    stanli_walnuts_opts ok;
    stanli_walnuts_opts_init(&ok);
    expect_true("walnuts_opts_check accepts initialized defaults",
                stanli_walnuts_opts_check(&ok, err, sizeof err) == 0);
    ok.max_error = 2.0;
    expect_true("walnuts_opts_check accepts positive max_error",
                stanli_walnuts_opts_check(&ok, err, sizeof err) == 0);
    expect_true("walnuts_opts_check rejects null",
                stanli_walnuts_opts_check(nullptr, err, sizeof err) != 0);

    stanli_walnuts_opts bad;
    stanli_walnuts_opts_init(&bad);
    bad.chains = 0;
    expect_true("walnuts_opts_check rejects chains = 0",
                stanli_walnuts_opts_check(&bad, err, sizeof err) != 0);
    expect_true("walnuts rejects chains = 0",
                stanli_sample_walnuts(model, &bad, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, err, sizeof err) < 0);
    stanli_walnuts_opts_init(&bad);
    bad.refresh = -1;
    expect_true("walnuts_opts_check rejects refresh = -1",
                stanli_walnuts_opts_check(&bad, err, sizeof err) != 0);
    expect_true("walnuts rejects refresh = -1",
                stanli_sample_walnuts(model, &bad, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, err, sizeof err) < 0);
    stanli_walnuts_opts_init(&bad);
    bad.max_error = -0.5;
    expect_true("walnuts_opts_check rejects negative max_error",
                stanli_walnuts_opts_check(&bad, err, sizeof err) != 0);
    expect_true("walnuts rejects negative max_error",
                stanli_sample_walnuts(model, &bad, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, err, sizeof err) < 0);
    stanli_walnuts_opts_init(&bad);
    bad.max_error = std::numeric_limits<double>::quiet_NaN();
    expect_true("walnuts_opts_check rejects NaN max_error",
                stanli_walnuts_opts_check(&bad, err, sizeof err) != 0);
    stanli_walnuts_opts_init(&bad);
    bad.max_error = std::numeric_limits<double>::infinity();
    expect_true("walnuts_opts_check rejects Inf max_error",
                stanli_walnuts_opts_check(&bad, err, sizeof err) != 0);
  }
  // Legacy ABI canary + nonzero trailing padding + stanli_sample_walnuts_ex().
  {
    const int64_t n_u = stanli_n_unconstrained(model);
    std::vector<double> inv_m((size_t)(2 * n_u), -1.0);
    std::vector<double> wsec(2, -1.0), ssec(2, -1.0);
    std::vector<double> wstats((size_t)(2 * 10 * 2), -1.0);
    std::vector<double> dr((size_t)(2 * 10 * n_u));
    std::vector<double> st((size_t)(2 * 10 * STANLI_N_SAMPLER_COLS));

    // Confirm stanli_walnuts_opts_init() never writes past legacy struct size.
    constexpr size_t kLegacySize = sizeof(void*) == 8 ? 64 : 56;
    expect_true("walnuts_opts frozen at legacy size",
                sizeof(stanli_walnuts_opts) == kLegacySize);
    alignas(stanli_walnuts_opts) unsigned char raw_opts[kLegacySize + 16];
    std::memset(raw_opts, 0xA5, sizeof raw_opts);
    stanli_walnuts_opts_init(reinterpret_cast<stanli_walnuts_opts*>(raw_opts));
    bool canary_ok = true;
    for (size_t i = kLegacySize; i < sizeof raw_opts; ++i)
      canary_ok = canary_ok && (raw_opts[i] == 0xA5);
    expect_true("walnuts_opts_init preserves canary past legacy size",
                canary_ok);

    // Nonzero bytes in trailing padding after `refresh` must be ignored.
    auto* pad_wo = reinterpret_cast<stanli_walnuts_opts*>(raw_opts);
    pad_wo->seed = 31;
    pad_wo->chains = 1;
    pad_wo->warmup = 10;
    pad_wo->samples = 5;
    const size_t pad_off = offsetof(stanli_walnuts_opts, refresh) + sizeof(int);
    if (pad_off < kLegacySize)
      std::memset(raw_opts + pad_off, 0xFF, kLegacySize - pad_off);
    err[0] = '\0';
    expect_true(
        "walnuts ignores nonzero legacy trailing padding",
        stanli_sample_walnuts(model, pad_wo, dr.data(), st.data(), nullptr,
                              nullptr, nullptr, err, sizeof err) == 0);

    // Extended outputs via stanli_sample_walnuts_ex().
    stanli_walnuts_opts wo;
    stanli_walnuts_opts_init(&wo);
    wo.seed = 31;
    wo.chains = 2;
    wo.warmup = 30;
    wo.samples = 10;
    stanli_walnuts_outputs wout;
    stanli_walnuts_outputs_init(&wout);
    wout.inv_metric = inv_m.data();
    wout.warmup_seconds = wsec.data();
    wout.sampling_seconds = ssec.data();
    wout.walnuts_stats = wstats.data();
    err[0] = '\0';
    expect_true("walnuts_ex extended outputs rc == 0",
                stanli_sample_walnuts_ex(model, &wo, dr.data(), st.data(),
                                         nullptr, nullptr, &wout, nullptr, err,
                                         sizeof err) == 0);
    bool ok_ext = true;
    for (double v : inv_m) ok_ext = ok_ext && std::isfinite(v) && v > 0.0;
    for (int c = 0; c < 2; ++c)
      ok_ext = ok_ext && std::isfinite(wsec[(size_t)c]) &&
               wsec[(size_t)c] >= 0.0 && std::isfinite(ssec[(size_t)c]) &&
               ssec[(size_t)c] >= 0.0;
    for (size_t i = 0; i < (size_t)(2 * 10); ++i)
      ok_ext = ok_ext && (wstats[2 * i] == 0.0 || wstats[2 * i] == 1.0) &&
               wstats[2 * i + 1] >= 0.0 && wstats[2 * i + 1] <= 5.0;
    expect_true("walnuts_ex extended outputs populated", ok_ext);

    // Truncated outputs struct_size (only inv_metric) must succeed safely.
    stanli_walnuts_outputs short_out;
    stanli_walnuts_outputs_init(&short_out);
    short_out.inv_metric = inv_m.data();
    short_out.struct_size = offsetof(stanli_walnuts_outputs, warmup_seconds);
    expect_true("walnuts_ex truncated outputs struct_size succeeds",
                stanli_sample_walnuts_ex(model, &wo, dr.data(), st.data(),
                                         nullptr, nullptr, &short_out, nullptr,
                                         err, sizeof err) == 0);
  }
  stanli_model_free(model);

  // Generated quantities model: write_array values are bitwise identical across
  // num_threads = 1 and num_threads = 4.
  if (stanli_has_embedded_stanc()) {
    const std::string gq_stan = R"(
      parameters { real mu; real<lower=0> sigma; }
      model { mu ~ normal(2, 1); sigma ~ exponential(1); }
      generated quantities { real y_rep = normal_rng(mu, sigma); }
    )";
    char cerr[8192]{};
    auto* gq_model = abi9_model_new_from_stan(gq_stan.c_str(), "{}", nullptr,
                                              cerr, sizeof cerr);
    expect_true(std::string("walnuts parallel gq model: ") + cerr,
                gq_model != nullptr);
    if (gq_model != nullptr) {
      const int64_t gn = stanli_n_unconstrained(gq_model);
      const int64_t gw = stanli_n_output_columns(gq_model);
      std::vector<double> gd1((size_t)(chains * samples * gn)),
          gs1((size_t)(chains * samples * STANLI_N_SAMPLER_COLS)),
          gv1((size_t)(chains * samples * gw)), gt1((size_t)chains);
      std::vector<double> gd4(gd1.size()), gs4(gs1.size()), gv4(gv1.size()),
          gt4((size_t)chains);
      expect_true("walnuts parallel gq seq",
                  run_par(gq_model, 1, gd1, gs1, gv1, gt1, 0, nullptr, nullptr,
                          nullptr, nullptr, nullptr) == 0);
      expect_true("walnuts parallel gq par",
                  run_par(gq_model, 4, gd4, gs4, gv4, gt4, 0, nullptr, nullptr,
                          nullptr, nullptr, nullptr) == 0);
      expect_true("walnuts parallel gq draws bitwise identical", gd1 == gd4);
      expect_true("walnuts parallel gq values bitwise identical", gv1 == gv4);
      stanli_model_free(gq_model);
    }
  }
}

void expect_sample_options_validated() {
  const std::string mir = slurp("tests/fixtures/es.mir");
  const std::string data = slurp("tests/fixtures/es.json");
  char err[8192]{};
  auto* model = stanli_model_new_with_opts(mir.c_str(), data.c_str(), nullptr,
                                           err, sizeof err);
  expect_true("option validation model", model != nullptr);
  if (!model) return;

  struct Case {
    const char* what;
    void (*mutate)(stanli_sample_opts&);
    const char* message;
  };
  const Case cases[] = {
      {"chains = 0", [](stanli_sample_opts& o) { o.chains = 0; },
       "chains must be an integer >= 1"},
      {"chains < 0", [](stanli_sample_opts& o) { o.chains = -3; },
       "chains must be an integer >= 1"},
      {"warmup < 0", [](stanli_sample_opts& o) { o.warmup = -1; },
       "warmup must be an integer >= 0"},
      {"samples < 0", [](stanli_sample_opts& o) { o.samples = -5; },
       "samples must be an integer >= 0"},
      {"thin = 0", [](stanli_sample_opts& o) { o.thin = 0; },
       "thin must be an integer >= 1"},
      {"max_depth = 0", [](stanli_sample_opts& o) { o.max_depth = 0; },
       "max_depth must be an integer >= 1"},
      {"delta = 0", [](stanli_sample_opts& o) { o.delta = 0.0; },
       "delta must be a number >= 0.1 and < 1"},
      {"delta = 0.05", [](stanli_sample_opts& o) { o.delta = 0.05; },
       "delta must be a number >= 0.1 and < 1"},
      {"delta = 1", [](stanli_sample_opts& o) { o.delta = 1.0; },
       "delta must be a number >= 0.1 and < 1"},
      {"delta = 1.5", [](stanli_sample_opts& o) { o.delta = 1.5; },
       "delta must be a number >= 0.1 and < 1"},
      {"delta = NaN",
       [](stanli_sample_opts& o) {
         o.delta = std::numeric_limits<double>::quiet_NaN();
       },
       "delta must be a number >= 0.1 and < 1"},
      {"init_radius < 0", [](stanli_sample_opts& o) { o.init_radius = -1.0; },
       "init_radius must be a finite number >= 0"},
      {"init_radius = Inf",
       [](stanli_sample_opts& o) {
         o.init_radius = std::numeric_limits<double>::infinity();
       },
       "init_radius must be a finite number >= 0"},
      {"chain_id < 0", [](stanli_sample_opts& o) { o.chain_id = -1; },
       "chain_id must be an integer >= 0"},
  };
  for (const Case& c : cases) {
    stanli_sample_opts opts;
    stanli_sample_opts_init(&opts);
    opts.chains = 1;
    opts.warmup = 5;
    opts.samples = 5;
    c.mutate(opts);
    err[0] = '\0';
    expect_true(std::string("check rejects ") + c.what,
                stanli_sample_opts_check(&opts, err, sizeof err) != 0 &&
                    std::string(err) == c.message);

    const int64_t n = stanli_n_unconstrained(model);
    const int64_t chains = opts.chains > 0 ? opts.chains : 1;
    const int64_t rows = std::max<int64_t>(
        1, std::max<int64_t>(opts.samples, 0) + std::max(opts.warmup, 0));
    std::vector<double> draws((size_t)(chains * rows * n));
    err[0] = '\0';
    const int rc = abi9_sample_multi_metric(
        model, &opts, nullptr, 0, draws.data(), nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
    expect_true(std::string("sampling rejects ") + c.what,
                rc != 0 && std::string(err) == c.message);
  }

  stanli_sample_opts ok;
  stanli_sample_opts_init(&ok);
  err[0] = '\0';
  expect_true("default options pass the check",
              stanli_sample_opts_check(&ok, err, sizeof err) == 0);
  ok.chain_id = 0;
  ok.delta = 0.1;
  expect_true("chain id 0 and delta 0.1 pass the check, as in CmdStan",
              stanli_sample_opts_check(&ok, err, sizeof err) == 0);
  ok.warmup = 0;
  ok.samples = 0;
  expect_true("zero warmup and zero samples pass the check",
              stanli_sample_opts_check(&ok, err, sizeof err) == 0);

  // CmdStan refuses num_warmup=0 while adaptation is engaged.
  ok.chains = 1;
  ok.samples = 5;
  stanli_metric_opts metric;
  stanli_metric_opts_init(&metric);
  err[0] = '\0';
  const char* no_warmup =
      "warmup must be an integer >= 1 when adaptation is engaged; set "
      "adapt_engaged to 0 to sample without warmup";
  expect_true("sample check refuses warmup 0 with adaptation",
              stanli_sample_check(&ok, &metric, err, sizeof err) != 0 &&
                  std::string(err) == no_warmup);
  expect_true("sample check refuses warmup 0 with default adaptation",
              stanli_sample_check(&ok, nullptr, err, sizeof err) != 0);
  std::vector<double> draws((size_t)(5 * stanli_n_unconstrained(model)));
  err[0] = '\0';
  expect_true(
      "sampling refuses warmup 0 with adaptation",
      abi9_sample_multi_metric(model, &ok, &metric, 0, draws.data(), nullptr,
                               nullptr, nullptr, nullptr, nullptr, nullptr,
                               nullptr, nullptr, err, sizeof err) == -1 &&
          std::string(err) == no_warmup);
  metric.adapt_engaged = 0;
  expect_true("warmup 0 without adaptation passes",
              stanli_sample_check(&ok, &metric, err, sizeof err) == 0 &&
                  abi9_sample_multi_metric(model, &ok, &metric, 0, draws.data(),
                                           nullptr, nullptr, nullptr, nullptr,
                                           nullptr, nullptr, nullptr, nullptr,
                                           err, sizeof err) == 0);
  metric.adapt_engaged = 1;
  metric.metric = 7;
  expect_true("sample check refuses an unknown metric",
              stanli_sample_check(&ok, &metric, err, sizeof err) != 0 &&
                  std::string(err) ==
                      "metric must be STANLI_METRIC_UNIT, "
                      "STANLI_METRIC_DIAG or "
                      "STANLI_METRIC_DENSE");

  // Adapt options validation and streaming NUTS parity / grad_evals delta.
  stanli_adapt_opts adapt;
  stanli_adapt_opts_init(&adapt);
  expect_true("default adapt options pass the check",
              stanli_adapt_opts_check(&adapt, err, sizeof err) == 0);
  auto bad_adapt = adapt;
  bad_adapt.gamma = 0.0;
  expect_true("adapt check rejects gamma <= 0",
              stanli_adapt_opts_check(&bad_adapt, err, sizeof err) != 0);
  bad_adapt = adapt;
  bad_adapt.window = 0;
  expect_true("adapt check rejects window < 1",
              stanli_adapt_opts_check(&bad_adapt, err, sizeof err) != 0);
  bad_adapt = adapt;
  bad_adapt.stepsize_jitter = 1.5;
  expect_true("adapt check rejects stepsize_jitter > 1",
              stanli_adapt_opts_check(&bad_adapt, err, sizeof err) != 0);

  stanli_model_threading_info tinfo;
  stanli_model_threading_info_init(&tinfo);
  stanli_model_get_threading_info(model, &tinfo);
  expect_true(
      "threading info populated",
      tinfo.threads_per_chain >= 1 && tinfo.reduce_sum_notice != nullptr);

  stanli_sample_opts stream_opts;
  stanli_sample_opts_init(&stream_opts);
  stream_opts.seed = 19;
  stream_opts.chains = 2;
  stream_opts.chain_id = 1;
  stream_opts.warmup = 20;
  stream_opts.samples = 15;
  stream_opts.num_threads = 2;
  stanli_metric_opts ref_metric, stream_metric;
  stanli_metric_opts_init(&ref_metric);
  stanli_metric_opts_init(&stream_metric);
  const int64_t n = stanli_n_unconstrained(model);
  const int64_t w = stanli_n_output_columns(model);
  const int64_t stored = stanli_n_stored_draws(&stream_opts);
  std::vector<double> ref_draws((size_t)(2 * stored * n)),
      ref_stats((size_t)(2 * stored * STANLI_N_SAMPLER_COLS)),
      ref_vals((size_t)(2 * stored * w)), ref_eps(2), ref_inv((size_t)(2 * n));
  ref_metric.adapted_step_size = ref_eps.data();
  ref_metric.adapted_inv_metric = ref_inv.data();
  expect_true("reference multi_metric succeeds",
              abi9_sample_multi_metric(
                  model, &stream_opts, &ref_metric, 0, ref_draws.data(),
                  ref_stats.data(), ref_vals.data(), nullptr, nullptr, nullptr,
                  nullptr, nullptr, nullptr, err, sizeof err) == 0);

  struct StreamCap {
    std::vector<double> draws, stats, vals;
    std::vector<int64_t> counts;
    int64_t n = 0, w = 0, stored = 0;
    bool saw_null_wa = false;
    std::mutex mu;
  } cap;
  cap.draws.assign((size_t)(2 * stored * n), 0.0);
  cap.stats.assign((size_t)(2 * stored * STANLI_N_SAMPLER_COLS), 0.0);
  cap.vals.assign((size_t)(2 * stored * w), 0.0);
  cap.counts.assign(2, 0);
  cap.n = n;
  cap.w = w;
  cap.stored = stored;
  auto draw_cb = [](int32_t c, int64_t row, const double* q, const double* s,
                    const double* wa, int64_t n_wa, const char* wa_err,
                    void* user) {
    auto* self = static_cast<StreamCap*>(user);
    const int64_t at = (int64_t)c * self->stored + row;
    if (self->n > 0) std::copy_n(q, self->n, self->draws.data() + at * self->n);
    std::copy_n(s, STANLI_N_SAMPLER_COLS,
                self->stats.data() + at * STANLI_N_SAMPLER_COLS);
    if (wa == nullptr) {
      std::lock_guard<std::mutex> lk(self->mu);
      self->saw_null_wa = true;
    } else if (n_wa == self->w && wa_err == nullptr) {
      std::copy_n(wa, self->w, self->vals.data() + at * self->w);
    }
    std::lock_guard<std::mutex> lk(self->mu);
    self->counts[(size_t)c] += 1;
  };
  std::vector<double> st_eps(2), st_inv((size_t)(2 * n));
  stream_metric.adapted_step_size = st_eps.data();
  stream_metric.adapted_inv_metric = st_inv.data();
  int64_t grads1[2] = {0, 0}, grads2[2] = {0, 0};
  double setup_s = -1.0;
  expect_true(
      "streaming multi_stream succeeds",
      abi9_sample_multi_stream(
          model, &stream_opts, &stream_metric, &adapt, 0, 1, 0, nullptr,
          nullptr, nullptr, draw_cb, &cap, nullptr, nullptr, nullptr, nullptr,
          nullptr, nullptr, grads1, &setup_s, err, sizeof err) == 0 &&
          setup_s >= 0.0);
  expect_true("streaming matches multi_metric draws/stats/values/adaptation",
              cap.counts[0] == stored && cap.counts[1] == stored &&
                  !cap.saw_null_wa && cap.draws == ref_draws &&
                  cap.stats == ref_stats && cap.vals == ref_vals &&
                  st_eps == ref_eps && st_inv == ref_inv && grads1[0] > 0 &&
                  grads1[1] > 0);
  // Repeating the same call must report per-run grad evals, not cumulative.
  expect_true(
      "second streaming call reports per-run grad_evals",
      abi9_sample_multi_stream(
          model, &stream_opts, &stream_metric, &adapt, 0, 0, 0, nullptr,
          nullptr, nullptr, draw_cb, &cap, nullptr, nullptr, nullptr, nullptr,
          nullptr, nullptr, grads2, nullptr, err, sizeof err) == 0 &&
          cap.saw_null_wa && grads2[0] == grads1[0] && grads2[1] == grads1[1]);
  // Small delta (< 0.1) is allowed by stanli_sample_multi_stream.
  stream_opts.delta = 0.05;
  expect_true("streaming accepts delta 0.05 while sample_opts_check rejects it",
              stanli_sample_opts_check(&stream_opts, err, sizeof err) != 0 &&
                  abi9_sample_multi_stream(
                      model, &stream_opts, &stream_metric, &adapt, 0, 0, 0,
                      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                      nullptr, err, sizeof err) == 0);
  // Zero warmup with default adapt_engaged == 1 matches the CLI on the
  // streaming path while stanli_sample_check still enforces warmup >= 1.
  stream_opts.delta = 0.8;
  stream_opts.warmup = 0;
  stream_opts.samples = 5;
  stream_metric.adapt_engaged = 1;
  expect_true(
      "streaming accepts warmup 0 with adapt_engaged while sample_check "
      "rejects it",
      stanli_sample_check(&stream_opts, &stream_metric, err, sizeof err) != 0 &&
          abi9_sample_multi_stream(model, &stream_opts, &stream_metric, &adapt,
                                   0, 0, 0, nullptr, nullptr, nullptr, nullptr,
                                   nullptr, nullptr, nullptr, nullptr, nullptr,
                                   nullptr, nullptr, nullptr, nullptr, err,
                                   sizeof err) == 0);
  stanli_model_free(model);

  // Domain error in generated quantities reports wa_error and NaNs.
  const std::string rej_mir = slurp("tests/fixtures/execution_rng_reject.mir");
  stanli_model* rej_m = stanli_model_new_with_opts(rej_mir.c_str(), "{}",
                                                   nullptr, err, sizeof err);
  expect_true("build rejecting gq model", rej_m != nullptr);
  if (rej_m != nullptr) {
    struct RejCap {
      int n_err = 0;
      bool all_nan = true;
      std::string msg;
    } rej_cap;
    auto rej_cb = [](int32_t, int64_t, const double*, const double*,
                     const double* wa, int64_t n_wa, const char* wa_err,
                     void* user) {
      auto* self = static_cast<RejCap*>(user);
      if (wa_err != nullptr) {
        ++self->n_err;
        if (self->msg.empty()) self->msg = wa_err;
      }
      for (int64_t i = 0; i < n_wa; ++i)
        if (!std::isnan(wa[i])) self->all_nan = false;
    };
    stanli_sample_opts rej_opts;
    stanli_sample_opts_init(&rej_opts);
    rej_opts.chains = 1;
    rej_opts.warmup = 10;
    rej_opts.samples = 5;
    expect_true(
        "streaming gq reject surfaces wa_error and NaNs",
        abi9_sample_multi_stream(
            rej_m, &rej_opts, nullptr, nullptr, 0, 1, 0, nullptr, nullptr,
            nullptr, rej_cb, &rej_cap, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, err, sizeof err) == 0 &&
            rej_cap.n_err == 5 && rej_cap.all_nan && !rej_cap.msg.empty());
    stanli_model_free(rej_m);
  }

  // Empty reject("") in generated quantities still delivers a non-null error
  // pointer and NaNs to the streaming draw callback.
  if (stanli_has_embedded_stanc()) {
    stanli_model* empty_rej_m = from_stan(
        "parameters { real x; }\n"
        "model { x ~ normal(0, 1); }\n"
        "generated quantities { real y = 0; reject(\"\"); }\n");
    expect_true("build empty-reject gq model", empty_rej_m != nullptr);
    if (empty_rej_m != nullptr) {
      struct EmptyRejCap {
        int n_err = 0;
        bool all_nan = true;
      } cap;
      auto cb = [](int32_t, int64_t, const double*, const double*,
                   const double* wa, int64_t n_wa, const char* wa_err,
                   void* user) {
        auto* self = static_cast<EmptyRejCap*>(user);
        if (wa_err != nullptr) ++self->n_err;
        for (int64_t i = 0; i < n_wa; ++i)
          if (!std::isnan(wa[i])) self->all_nan = false;
      };
      stanli_sample_opts opts;
      stanli_sample_opts_init(&opts);
      opts.chains = 1;
      opts.warmup = 10;
      opts.samples = 2;
      expect_true("streaming gq empty reject surfaces non-null wa_error",
                  abi9_sample_multi_stream(empty_rej_m, &opts, nullptr, nullptr,
                                           0, 1, 0, nullptr, nullptr, nullptr,
                                           cb, &cap, nullptr, nullptr, nullptr,
                                           nullptr, nullptr, nullptr, nullptr,
                                           nullptr, err, sizeof err) == 0 &&
                      cap.n_err == 2 && cap.all_nan);
      stanli_model_free(empty_rej_m);
    }
  }
}

double type7_quantile(std::vector<double> x, double p) {
  std::sort(x.begin(), x.end());
  const double h = (double)(x.size() - 1) * p;
  const size_t lo = (size_t)std::floor(h);
  if (lo + 1 >= x.size()) return x.back();
  return x[lo] + (h - (double)lo) * (x[lo + 1] - x[lo]);
}

void expect_summary_stats() {
  const int64_t C = 4, N = 1000, P = 2;
  std::vector<double> d((size_t)(C * N * P));
  std::mt19937 rng(17);
  std::exponential_distribution<double> ex(1.0);
  std::vector<double> x;
  for (int64_t c = 0; c < C; ++c)
    for (int64_t i = 0; i < N; ++i) {
      const double v = 3.0 + ex(rng);
      d[(size_t)((c * N + i) * P + 0)] = v;
      d[(size_t)((c * N + i) * P + 1)] = 5.0;
      x.push_back(v);
    }
  double mean = 0;
  for (double v : x) mean += v;
  mean /= (double)x.size();
  double ss = 0;
  for (double v : x) ss += (v - mean) * (v - mean);
  const double sd = std::sqrt(ss / (double)(x.size() - 1));

  std::vector<double> out((size_t)(P * STANLI_N_SUMMARY_STATS), -1.0);
  expect_true("summary_stats succeeds",
              stanli_summary_stats(d.data(), C, N, P, out.data()) == 0);
  const double* r = out.data();
  const auto near = [](double got, double want) {
    return std::fabs(got - want) <= 1e-12 * std::max(1.0, std::fabs(want));
  };
  expect_true("summary mean", near(r[STANLI_STAT_MEAN], mean));
  expect_true("summary sd", near(r[STANLI_STAT_SD], sd));
  expect_true("summary q5", near(r[STANLI_STAT_Q5], type7_quantile(x, 0.05)));
  expect_true("summary q50", near(r[STANLI_STAT_Q50], type7_quantile(x, 0.5)));
  expect_true("summary q95", near(r[STANLI_STAT_Q95], type7_quantile(x, 0.95)));
  expect_true("summary rhat near 1",
              r[STANLI_STAT_RHAT] > 0.99 && r[STANLI_STAT_RHAT] < 1.02);
  expect_true("summary bulk ess",
              r[STANLI_STAT_ESS_BULK] > 2000 && r[STANLI_STAT_ESS_BULK] < 6000);
  expect_true("summary tail ess",
              r[STANLI_STAT_ESS_TAIL] > 1500 && r[STANLI_STAT_ESS_TAIL] < 6000);
  expect_true("summary mcse mean",
              r[STANLI_STAT_MCSE_MEAN] > 0.5 * sd / std::sqrt(4000.0) &&
                  r[STANLI_STAT_MCSE_MEAN] < 2.0 * sd / std::sqrt(4000.0));
  expect_true("summary mcse sd",
              r[STANLI_STAT_MCSE_SD] > 0 && r[STANLI_STAT_MCSE_SD] < 0.1);
  const double* k = out.data() + STANLI_N_SUMMARY_STATS;
  expect_true("constant column mean",
              k[STANLI_STAT_MEAN] == 5.0 && k[STANLI_STAT_Q50] == 5.0);
  expect_true("constant column has no rhat or ess",
              std::isnan(k[STANLI_STAT_RHAT]) &&
                  std::isnan(k[STANLI_STAT_ESS_BULK]) &&
                  std::isnan(k[STANLI_STAT_ESS_TAIL]));

  std::vector<double> split((size_t)(2 * 500));
  for (int64_t c = 0; c < 2; ++c)
    for (int64_t i = 0; i < 500; ++i)
      split[(size_t)(c * 500 + i)] = ex(rng) + (c == 0 ? 0.0 : 10.0);
  double s[STANLI_N_SUMMARY_STATS];
  expect_true("summary reads chains as chains",
              stanli_summary_stats(split.data(), 2, 500, 1, s) == 0 &&
                  s[STANLI_STAT_RHAT] > 1.5);
}

void expect_diagnose_text() {
  enum {
    kAcceptStat = 1,
    kStepsize,
    kTreedepth,
    kLeapfrog,
    kDivergent,
    kEnergy
  };
  const int64_t C = 4, N = 1000;
  std::vector<double> d((size_t)(C * N));
  std::vector<double> st((size_t)(C * N * STANLI_N_SAMPLER_COLS), 0.0);
  std::mt19937 rng(23);
  std::normal_distribution<double> nd(0, 1);
  for (int64_t c = 0; c < C; ++c)
    for (int64_t i = 0; i < N; ++i) {
      d[(size_t)(c * N + i)] = nd(rng);
      double* row = &st[(size_t)((c * N + i) * STANLI_N_SAMPLER_COLS)];
      row[kAcceptStat] = 0.9;
      row[kStepsize] = 0.5;
      row[kTreedepth] = (c == 1 && i < 2) ? 4 : 3;
      row[kEnergy] = nd(rng);
    }
  const char* names[] = {"mu"};
  const auto text = [&](const double* draws, const char* const* nm,
                        const double* stats, int max_depth) {
    const int64_t need =
        abi9_diagnose_text(draws, C, N, 1, nm, stats, max_depth, nullptr, 0);
    std::vector<char> buf((size_t)std::max<int64_t>(need, 1));
    abi9_diagnose_text(draws, C, N, 1, nm, stats, max_depth, buf.data(),
                       buf.size());
    const std::string t(buf.data());
    expect_true("diagnose_text reports its full length",
                need > 1 && t.size() + 1 == (size_t)need && t.back() == '\n');
    return t;
  };
  const auto has = [](const std::string& t, const char* s) {
    return t.find(s) != std::string::npos;
  };

  const auto counts = [&](const double* draws, const double* stats,
                          int max_depth) {
    int failed = -1, unavailable = -1;
    const int rc = abi9_diagnose_counts(draws, C, N, 1, stats, max_depth,
                                        &failed, &unavailable);
    expect_true("diagnose_counts succeeds", rc == 0);
    return std::make_pair(failed, unavailable);
  };

  const std::string ok = text(d.data(), names, st.data(), 10);
  expect_true("converged counts",
              counts(d.data(), st.data(), 10) == std::make_pair(0, 0));
  expect_true("converged text: " + ok,
              has(ok, "No divergent transitions.") &&
                  has(ok,
                      "No transitions saturated the maximum treedepth "
                      "of 10.") &&
                  has(ok, "E-BFMI is above 0.3 in every chain.") &&
                  has(ok, "R-hat is below") && has(ok, ", mu).") &&
                  has(ok, "Bulk ESS is at least") &&
                  has(ok, "Tail ESS is at least") &&
                  has(ok, "No problems detected."));
  const std::string depth = text(d.data(), names, st.data(), 4);
  expect_true("max_depth reaches the check: " + depth,
              has(depth,
                  "2 of 4000 transitions saturated the maximum "
                  "treedepth of 4."));
  st[(size_t)(5 * STANLI_N_SAMPLER_COLS + kDivergent)] = 1;
  const std::string div = text(d.data(), names, st.data(), 10);
  expect_true("divergences reach the text: " + div,
              has(div, "1 of 4000 transitions (0.0%) diverged.") &&
                  has(div, "1 diagnostic check failed."));
  expect_true("divergences reach the counts",
              counts(d.data(), st.data(), 10) == std::make_pair(1, 0));
  expect_true("max_depth reaches the counts",
              counts(d.data(), st.data(), 4) == std::make_pair(2, 0));
  const std::string draws_only = text(d.data(), nullptr, nullptr, 10);
  expect_true("null stats run only the R-hat and ESS half: " + draws_only,
              !has(draws_only, "divergent") && !has(draws_only, "E-BFMI") &&
                  has(draws_only, "R-hat is below"));

  for (int64_t i = 0; i < N; ++i) d[(size_t)(3 * N + i)] += 10.0;
  const std::string split = text(d.data(), names, nullptr, 10);
  expect_true("split chains name the parameter: " + split,
              has(split, "R-hat reaches") && has(split, "(mu)"));
  const auto split_counts = counts(d.data(), nullptr, 10);
  expect_true("split chains fail a check in the counts",
              split_counts.first >= 1 && split_counts.second == 0);
  {
    std::vector<double> one(d.begin(), d.begin() + C);
    std::vector<double> one_stats(st.begin(),
                                  st.begin() + C * STANLI_N_SAMPLER_COLS);
    int failed = -1, unavailable = -1;
    expect_true("one draw per chain",
                abi9_diagnose_counts(one.data(), C, 1, 1, one_stats.data(), 10,
                                     &failed, &unavailable) == 0);
    expect_true("one draw per chain leaves checks unavailable",
                unavailable > 0);
  }

  // stanli_diagnose_report gives the text and the counts from one call, and
  // they agree with the two older entry points.
  for (const double* stats : {static_cast<const double*>(st.data()),
                              static_cast<const double*>(nullptr)}) {
    const int64_t need_text =
        abi9_diagnose_text(d.data(), C, N, 1, names, stats, 4, nullptr, 0);
    std::vector<char> buf((size_t)need_text, 'z');
    int failed = -1, unavailable = -1;
    const int64_t need_report =
        stanli_diagnose_report(d.data(), C, N, 1, names, stats, 4, &failed,
                               &unavailable, buf.data(), buf.size());
    expect_true("diagnose_report needs as many bytes as diagnose_text",
                need_report == need_text);
    expect_true("diagnose_report text equals diagnose_text",
                std::string(buf.data()) == text(d.data(), names, stats, 4));
    expect_true(
        "diagnose_report counts equal diagnose_counts",
        std::make_pair(failed, unavailable) == counts(d.data(), stats, 4));
  }
  {
    // Every out-param may be null: the call still reports the full length.
    const int64_t need_all = stanli_diagnose_report(
        d.data(), C, N, 1, names, st.data(), 10, nullptr, nullptr, nullptr, 0);
    expect_true(
        "diagnose_report with no outputs reports the length",
        need_all == (int64_t)text(d.data(), names, st.data(), 10).size() + 1);
    // Counts only, with a zero-length buffer that must stay untouched.
    int failed = -1, unavailable = -1;
    char untouched = 'q';
    expect_true(
        "diagnose_report fills counts without a buffer",
        stanli_diagnose_report(d.data(), C, N, 1, names, st.data(), 10, &failed,
                               &unavailable, &untouched, 0) == need_all &&
            untouched == 'q' &&
            std::make_pair(failed, unavailable) ==
                counts(d.data(), st.data(), 10));
    // A short buffer is truncated and terminated; the counts are complete,
    // and a retry with the returned size gets the whole text.
    char short_buf[16];
    failed = unavailable = -1;
    const int64_t need_short =
        stanli_diagnose_report(d.data(), C, N, 1, names, st.data(), 10, &failed,
                               nullptr, short_buf, sizeof short_buf);
    std::vector<char> full((size_t)need_short);
    stanli_diagnose_report(d.data(), C, N, 1, names, st.data(), 10, nullptr,
                           &unavailable, full.data(), full.size());
    expect_true(
        "diagnose_report truncates, then retries in full",
        need_short == need_all && failed >= 0 && unavailable >= 0 &&
            std::string(short_buf) ==
                std::string(full.data()).substr(0, sizeof short_buf - 1) &&
            std::string(full.data()).size() + 1 == (size_t)need_short);
    // Bad arguments return 0 and write nothing.
    failed = unavailable = 7;
    char kept[4] = "abc";
    expect_true(
        "diagnose_report rejects null draws",
        stanli_diagnose_report(nullptr, C, N, 1, names, st.data(), 10, &failed,
                               &unavailable, kept, sizeof kept) == 0 &&
            failed == 7 && unavailable == 7 && std::string(kept) == "abc");
    expect_true(
        "diagnose_report rejects negative shapes",
        stanli_diagnose_report(d.data(), -1, N, 1, names, st.data(), 10,
                               &failed, &unavailable, kept, sizeof kept) == 0 &&
            failed == 7 && std::string(kept) == "abc");
    expect_true(
        "diagnose_report rejects null draws",
        stanli_diagnose_report(nullptr, C, N, 1, names, st.data(), 10, &failed,
                               &unavailable, kept, sizeof kept) == 0);
  }

  char small[8];
  const int64_t need = abi9_diagnose_text(d.data(), C, N, 1, names, nullptr, 10,
                                          small, sizeof small);
  expect_true("a short buffer is truncated and terminated",
              need == (int64_t)split.size() + 1 &&
                  std::string(small) == split.substr(0, sizeof small - 1));

  // Long parameter name (> 64 KiB) forces callers with a 64 KiB initial
  // buffer to retry with the returned required length without truncation.
  {
    const std::string long_name = "param_" + std::string(70000, 'x');
    const char* long_names[] = {long_name.c_str()};
    std::vector<char> init_buf(65536, '\0');
    const int64_t long_need =
        abi9_diagnose_text(d.data(), C, N, 1, long_names, nullptr, 10,
                           init_buf.data(), init_buf.size());
    expect_true("long parameter name exceeds 64 KiB",
                long_need > (int64_t)init_buf.size());
    std::vector<char> full_buf((size_t)long_need, '\0');
    const int64_t long_need2 =
        abi9_diagnose_text(d.data(), C, N, 1, long_names, nullptr, 10,
                           full_buf.data(), full_buf.size());
    const std::string full_text(full_buf.data());
    expect_true("long parameter name retry succeeds untruncated",
                long_need2 == long_need &&
                    full_text.size() + 1 == (size_t)long_need &&
                    full_text.find(long_name) != std::string::npos);
  }
}

void expect_null_and_worker_safety() {
  char err[512]{};
  double q = 0.0, lp = 0.0, g = 0.0, h = 0.0;
  expect_true("null model n_unconstrained",
              stanli_n_unconstrained(nullptr) == 0);
  expect_true("null model grad_err",
              abi9_grad_err(nullptr, &q, &lp, &g, err, sizeof err) != 0);
  expect_true("null model reduce_sum_count",
              stanli_reduce_sum_count(nullptr) == 0);
  expect_true("null model n_reduce_sum_fallbacks",
              stanli_n_reduce_sum_fallbacks(nullptr) == 0);
  expect_true("null model reduce_sum_fallback",
              stanli_reduce_sum_fallback(nullptr, 0) == nullptr);
  expect_true("null sparse_factor nnz", stanli_sparse_factor_nnz(nullptr) == 0);
  expect_true("null whitening warnings",
              stanli_whitening_n_warnings(nullptr) == 0 &&
                  stanli_whitening_outer_message(nullptr) == nullptr &&
                  stanli_whitening_warning(nullptr, 0) == nullptr);
  {
    int64_t col_ptr[3] = {0, 1, -5};
    int64_t row_idx[1] = {0};
    double values[1] = {1.0};
    err[0] = '\0';
    stanli_sparse_factor* f = stanli_sparse_factor_new(
        2, col_ptr, row_idx, values, nullptr, err, sizeof err);
    expect_true("sparse_factor rejects negative nnz", f == nullptr);
    if (f) stanli_sparse_factor_free(f);
  }
  {
    const std::string mir = slurp("tests/fixtures/es.mir");
    const std::string data = slurp("tests/fixtures/es.json");
    auto* m = stanli_model_new_with_opts(mir.c_str(), data.c_str(), nullptr,
                                         err, sizeof err);
    expect_true("worker hessian model", m != nullptr);
    if (m != nullptr) {
      const int64_t n = stanli_n_unconstrained(m);
      std::vector<double> qv((size_t)n, 0.0), gv((size_t)n, 0.0),
          hv((size_t)(n * n), 0.0);
      int rc = -1, interrupted = 0;
      std::thread worker([&]() {
        auto stop_now = [](void*) -> int { return 1; };
        rc = abi9_hessian_with_poll(m, qv.data(), &lp, gv.data(), hv.data(),
                                    stop_now, nullptr, &interrupted, err,
                                    sizeof err);
      });
      worker.join();
      expect_true("worker thread hessian interrupt succeeds cleanly",
                  rc == 0 && interrupted == 1);
      expect_true(
          "null buffer hessian refused",
          abi9_hessian_with_poll(m, nullptr, &lp, gv.data(), &h, nullptr,
                                 nullptr, nullptr, err, sizeof err) != 0);
      stanli_model_free(m);
    }
  }
}

}  // namespace

void expect_interpreter_policy(const char* fixture) {
  const std::string mir = slurp(fixture);
  const std::string tag(fixture);
  char err[8192]{};
  stanli_model_opts strict;
  stanli_model_opts_init(&strict);
  stanli_model* model =
      stanli_model_new_with_opts(mir.c_str(), "{}", &strict, err, sizeof err);
  if (model != nullptr) {
    stanli_model_free(model);
  } else {
    ++failures;
    std::printf("FAIL strict construction for %s: %s\n", fixture, err);
  }
  test_setenv("STANLI_NO_INTERPRETER", "1", 1);
  model =
      stanli_model_new_with_opts(mir.c_str(), "{}", nullptr, err, sizeof err);
  test_unsetenv("STANLI_NO_INTERPRETER");
  if (model == nullptr) {
    ++failures;
    std::printf("FAIL model construction for %s: %s\n", fixture, err);
    return;
  }
  stanli_model_free(model);
}

// A solver callback in log_prob that StanLIR cannot express refuses the
// model under every option: no solver op calls back into the MIR
// interpreter.
void expect_callback_refused(const char* fixture, const char* callback,
                             const char* reason) {
  const std::string mir = slurp(fixture);
  const std::string tag(fixture);
  char err[8192]{};
  stanli_model* model =
      stanli_model_new_with_opts(mir.c_str(), "{}", nullptr, err, sizeof err);
  const std::string error(err);
  expect_true(tag + " refused by default", model == nullptr);
  if (model != nullptr) stanli_model_free(model);
  expect_true(tag + " error names the callback: " + error,
              error.find(callback) != std::string::npos);
  expect_true(tag + " error carries the reason: " + error,
              error.find(reason) != std::string::npos &&
                  error.find("StanLIR") != std::string::npos);
}

// A draw whose generated quantities reject (gamma_rng with a negative
// shape) does not stop the model from loading: write_array is compiled, so
// its columns are known, and each row fails when it runs, as in CmdStan.
void test_rejecting_write_array_loads() {
  const std::string mir = slurp("tests/fixtures/execution_rng_reject.mir");
  char err[8192]{};
  stanli_model* model =
      stanli_model_new_with_opts(mir.c_str(), "{}", nullptr, err, sizeof err);
  expect_true(std::string("rejecting write_array loads: ") + err,
              model != nullptr);
  if (model == nullptr) return;
  expect_true("rejecting write_array has its columns",
              stanli_wa_n_columns(model) == 3);
  std::vector<double> row((size_t)stanli_wa_n_columns(model));
  const double q = 0.1;
  abi9_wa_seed(model, 1);
  expect_true("each write_array row rejects",
              stanli_wa_row(model, &q, row.data()) != 0);
  stanli_model_free(model);
}

// A write_array statement that neither the graph nor a StanLIR region can
// hold refuses the model under every option: write_array has no
// interpreter.
void expect_write_array_refused(const char* fixture, const char* reason) {
  const std::string mir = slurp(fixture);
  const std::string tag(fixture);
  char err[8192]{};
  stanli_model* model =
      stanli_model_new_with_opts(mir.c_str(), "{}", nullptr, err, sizeof err);
  const std::string error(err);
  expect_true(tag + " refused by default", model == nullptr);
  if (model != nullptr) stanli_model_free(model);
  expect_true(
      tag + " error carries the reason: " + error,
      error.find("write_array cannot be compiled") != std::string::npos &&
          error.find(reason) != std::string::npos);
}

// Null options build with seed 1; only the same construction seed reproduces
// a model's transformed data.
void test_transformed_data_seed() {
  const std::string mir = slurp("tests/fixtures/tdrng.mir");
  char err[8192]{};
  stanli_model* one =
      stanli_model_new_with_opts(mir.c_str(), "{}", nullptr, err, sizeof err);
  stanli_model_opts opts;
  stanli_model_opts_init(&opts);
  stanli_model* seeded =
      stanli_model_new_with_opts(mir.c_str(), "{}", &opts, err, sizeof err);
  opts.seed = 2;
  stanli_model* other =
      stanli_model_new_with_opts(mir.c_str(), "{}", &opts, err, sizeof err);
  expect_true(std::string("transformed-data seed construction: ") + err,
              one != nullptr && seeded != nullptr && other != nullptr);
  if (one != nullptr && seeded != nullptr && other != nullptr) {
    const double q[1] = {0.0};
    const auto row = [&](stanli_model* m) {
      std::vector<double> out((size_t)stanli_wa_n_columns(m));
      expect_true("transformed-data seed wa_row",
                  stanli_wa_row(m, q, out.data()) == 0);
      return out;
    };
    const std::vector<double> r1 = row(one), r2 = row(seeded), r3 = row(other);
    expect_true("transformed-data seed column count", r1.size() == 11);
    expect_true("transformed data reports its draw",
                stanli_transformed_data_rng(one) == 1);
    expect_true("unseeded construction draws transformed data at seed 1",
                r1 == r2);
    expect_true("a different construction seed changes transformed data",
                r1.size() == r3.size() && r1 != r3);
  }
  stanli_model_free(one);
  stanli_model_free(seeded);
  stanli_model_free(other);
  // Generated-quantities draws do not make a model seed-dependent.
  const std::string gq = slurp("tests/fixtures/gq_scalar_rng.mir");
  stanli_model* gq_only =
      stanli_model_new_with_opts(gq.c_str(), "{}", nullptr, err, sizeof err);
  expect_true("generated-quantities-only RNG model construction",
              gq_only != nullptr);
  if (gq_only != nullptr)
    expect_true("generated-quantities draws are not construction draws",
                stanli_transformed_data_rng(gq_only) == 0);
  stanli_model_free(gq_only);

  // Static MIR check matches transformed data without building the model.
  expect_true(
      "mir_has_transformed_data_rng direct td",
      stanli_mir_has_transformed_data_rng(mir.c_str(), err, sizeof err) == 1);
  expect_true(
      "mir_has_transformed_data_rng gq-only",
      stanli_mir_has_transformed_data_rng(gq.c_str(), err, sizeof err) == 0);
  err[0] = '\0';
  expect_true(
      "mir_has_transformed_data_rng null",
      stanli_mir_has_transformed_data_rng(nullptr, err, sizeof err) == -1 &&
          err[0] != '\0');
  err[0] = '\0';
  expect_true(
      "mir_has_transformed_data_rng invalid",
      stanli_mir_has_transformed_data_rng("(bad)", err, sizeof err) == -1 &&
          err[0] != '\0');
  if (stanli_has_embedded_stanc()) {
    const auto mir_of = [&](const char* src) {
      char* m = abi9_stan_to_mir_with_opts(src, nullptr, 0, err, sizeof err);
      std::string s = m ? m : "";
      stanli_string_free(m);
      return s;
    };
    const std::string udf_mir = mir_of(R"(
      functions {
        real helper_rng() { return normal_rng(0, 1); }
        real wrap_rng() { return helper_rng(); }
      }
      transformed data { real z = wrap_rng(); }
      parameters { real x; }
      model { x ~ normal(z, 1); }
    )");
    expect_true("mir_has_transformed_data_rng transitive udf",
                !udf_mir.empty() && stanli_mir_has_transformed_data_rng(
                                        udf_mir.c_str(), err, sizeof err) == 1);
    const std::string void_udf_mir = mir_of(R"(
      functions {
        void log_draw_rng() { print(normal_rng(0, 1)); }
      }
      transformed data { log_draw_rng(); }
      parameters { real x; }
      model { x ~ std_normal(); }
    )");
    expect_true("mir_has_transformed_data_rng void udf stmt",
                !void_udf_mir.empty() &&
                    stanli_mir_has_transformed_data_rng(void_udf_mir.c_str(),
                                                        err, sizeof err) == 1);
    const std::string det_mir = mir_of(R"(
      functions {
        real helper_rng() { return normal_rng(0, 1); }
      }
      parameters { real x; }
      model { x ~ std_normal(); }
      generated quantities { real y = helper_rng(); }
    )");
    expect_true("mir_has_transformed_data_rng unused udf in gq",
                !det_mir.empty() && stanli_mir_has_transformed_data_rng(
                                        det_mir.c_str(), err, sizeof err) == 0);
  }
}

// threads_per_chain on auto (the default) may give chains spare cores for an
// outlined loop; 1 and STAN_NUM_THREADS opt out. The chunks never depend on
// the thread count, so all three give the same draws, bit for bit. Auto
// times the loop and, on a machine with cores to spare, runs it on a team;
// the opt-outs never time it or start a team.
void test_threads_per_chain_auto() {
  if (!stanli_has_embedded_stanc()) return;
  const char* code = R"(
    data {
      int<lower=1> N;
      int<lower=1> M;
      array[N] int<lower=1, upper=M> g;
      vector[N] y;
    }
    parameters { vector[M] a; real<lower=0> s; }
    model {
      a ~ normal(0, 1);
      s ~ lognormal(0, 1);
      for (n in 1:N) {
        vector[3] lp;
        for (k in 1:3) lp[k] = normal_lpdf(y[n] | a[g[n]] * k, s);
        if (y[n] > 0) target += log_sum_exp(lp);
        else target += lp[1];
      }
    }
  )";
  // Long enough that the loop takes well over kParForAutoMinNs (50 us) in
  // generated code, so that auto picks the team on any machine with cores to
  // spare: on an M-series Mac 6000 rows measure about 200 us, so 30000 leave a
  // margin of about twenty.
  constexpr int N = 30000, M = 7;
  std::string data = "{\"N\":" + std::to_string(N) +
                     ",\"M\":" + std::to_string(M) + ",\"g\":[";
  for (int i = 0; i < N; ++i)
    data += (i ? "," : "") + std::to_string(1 + (i * 5) % M);
  data += "],\"y\":[";
  char buf[64];
  for (int i = 0; i < N; ++i) {
    std::snprintf(buf, sizeof buf, "%s%.17g", i ? "," : "",
                  std::sin(0.37 * i) * 1.5);
    data += buf;
  }
  data += "]}";

  const char* outer = std::getenv("STAN_NUM_THREADS");
  const std::string saved = outer != nullptr ? outer : "";
  const bool had = outer != nullptr;
  struct Counts {
    int64_t team = 0, serial = 0, auto_probe = 0, auto_declined = 0;
  };
  const auto counts = [] {
    Counts c;
    stanli_parfor_dispatch_counts(&c.team, &c.serial, &c.auto_probe,
                                  &c.auto_declined);
    return c;
  };
  const auto sample = [&](int threads_per_chain, const char* stan_num_threads,
                          std::vector<double>* draws, Counts* delta,
                          int num_threads = 2) {
    if (stan_num_threads != nullptr)
      test_setenv("STAN_NUM_THREADS", stan_num_threads);
    else
      test_unsetenv("STAN_NUM_THREADS");
    char err[8192]{};
    stanli_model_opts mopts;
    stanli_model_opts_init(&mopts);
    if (threads_per_chain >= 0) mopts.threads_per_chain = threads_per_chain;
    stanli_model* m =
        abi9_model_new_from_stan(code, data.c_str(), &mopts, err, sizeof err);
    if (m == nullptr) {
      expect_true(std::string("auto threads model compiles: ") + err, false);
      return;
    }
    stanli_sample_opts opts;
    stanli_sample_opts_init(&opts);
    opts.seed = 4242;
    opts.chains = 2;
    opts.warmup = 25;
    opts.samples = 25;
    opts.num_threads = num_threads;
    draws->assign((size_t)(opts.chains * stanli_n_stored_draws(&opts) *
                           stanli_n_unconstrained(m)),
                  0.0);
    const Counts before = counts();
    const int rc = abi9_sample_multi_metric(
        m, &opts, nullptr, 0, draws->data(), nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, err, sizeof err);
    const Counts after = counts();
    *delta = {after.team - before.team, after.serial - before.serial,
              after.auto_probe - before.auto_probe,
              after.auto_declined - before.auto_declined};
    expect_true(std::string("auto threads sample: ") + err, rc == 0);
    stanli_model_free(m);
  };
  std::vector<double> auto_draws, one_draws, pinned_draws, default_draws,
      sequential_draws;
  Counts auto_delta, default_delta, one_delta, pinned_delta, sequential_delta;
  sample(STANLI_THREADS_PER_CHAIN_AUTO, nullptr, &auto_draws, &auto_delta);
  sample(-1, nullptr, &default_draws, &default_delta);  // opts_init's default
  sample(1, nullptr, &one_draws, &one_delta);
  sample(STANLI_THREADS_PER_CHAIN_AUTO, "1", &pinned_draws, &pinned_delta);
  // One chain at a time: each has the whole machine to itself.
  sample(STANLI_THREADS_PER_CHAIN_AUTO, nullptr, &sequential_draws,
         &sequential_delta, 1);
  if (had)
    test_setenv("STAN_NUM_THREADS", saved.c_str());
  else
    test_unsetenv("STAN_NUM_THREADS");
  const auto same = [](const std::vector<double>& a,
                       const std::vector<double>& b) {
    return !a.empty() && a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
  };
  expect_true("auto threads: opts_init default is auto",
              same(default_draws, auto_draws));
  expect_true("auto threads: STAN_NUM_THREADS=1 draws byte-identical to auto",
              same(pinned_draws, auto_draws));
  expect_true("auto threads: sequential chains draws byte-identical to auto",
              same(sequential_draws, auto_draws));
  const auto no_parfor = [](const Counts& c) {
    return c.team == 0 && c.auto_probe == 0 && c.auto_declined == 0 &&
           c.serial == 0;
  };
  const auto quiet = [](const Counts& c) {
    return c.team == 0 && c.auto_probe == 0 && c.auto_declined == 0 &&
           c.serial > 0;
  };
  expect_true(
      "auto threads: pinned threads_per_chain 1 skips OP_PAR_FOR outlining",
      no_parfor(one_delta));
  expect_true(
      "auto threads: STAN_NUM_THREADS=1 never times the loop or "
      "starts a team",
      quiet(pinned_delta));
  // Pinned threads_per_chain=1 (inline) agrees tightly with auto (outlined)
  // on lp and grad; auto and threads_per_chain=2 match bit-for-bit.
  {
    const auto eval_grad = [&](int tpc, double* lp, std::vector<double>* grad) {
      char err[8192]{};
      stanli_model_opts mopts;
      stanli_model_opts_init(&mopts);
      mopts.threads_per_chain = tpc;
      stanli_model* m =
          abi9_model_new_from_stan(code, data.c_str(), &mopts, err, sizeof err);
      expect_true(std::string("auto threads grad model compiles: ") + err,
                  m != nullptr);
      if (!m) return;
      const int n = stanli_n_unconstrained(m);
      std::vector<double> q((size_t)n, 0.15);
      grad->assign((size_t)n, 0.0);
      const int rc = abi9_grad(m, q.data(), lp, grad->data());
      expect_true("auto threads grad succeeds", rc == 0);
      stanli_model_free(m);
    };
    double lp_auto = 0.0, lp_one = 0.0;
    std::vector<double> grad_auto, grad_one;
    eval_grad(STANLI_THREADS_PER_CHAIN_AUTO, &lp_auto, &grad_auto);
    eval_grad(1, &lp_one, &grad_one);
    bool close =
        grad_auto.size() == grad_one.size() &&
        std::fabs(lp_auto - lp_one) <= 1e-12 * (1.0 + std::fabs(lp_auto));
    for (size_t i = 0; close && i < grad_auto.size(); ++i)
      close = std::fabs(grad_auto[i] - grad_one[i]) <=
              1e-12 * (1.0 + std::fabs(grad_auto[i]));
    expect_true("auto threads: tpc=1 lp/grad agrees with auto within 1e-12",
                close);
    if (stanli_thread_safe()) {
      double lp_two = 0.0;
      std::vector<double> grad_two;
      eval_grad(2, &lp_two, &grad_two);
      expect_true("auto threads: tpc=2 lp/grad byte-identical to auto",
                  std::memcmp(&lp_auto, &lp_two, sizeof(double)) == 0 &&
                      same(grad_auto, grad_two));
    }
  }
  if (stanli_thread_safe()) {
    // A chain that gets spare cores times its loop: kParForAutoProbes (2)
    // runs of generated code at least, and at most kParForAutoMaxProbes (16)
    // per choice, which generated code that arrives late can make two.
    // Whether it gets them depends on the cores that the runtime counts
    // (with a CPU mask or cgroup quota), so ask it rather than guess.
    // Nothing else samples now, so the chains of one call are all that run.
    const bool two_get_cores = stanli_auto_threads_per_chain(2) > 1;
    const bool one_gets_cores = stanli_auto_threads_per_chain(1) > 1;
    const auto timed = [](const Counts& c) {
      return c.auto_probe >= 2 * 2 && c.auto_probe <= 2 * 2 * 16;
    };
    for (const Counts* c : {&auto_delta, &default_delta, &sequential_delta})
      expect_true("auto threads: at most kParForAutoMaxProbes timed runs",
                  c->auto_probe <= 2 * 2 * 16);
    if (two_get_cores)
      expect_true("auto threads: two chains at once each time the loop",
                  timed(auto_delta) && timed(default_delta));
    if (one_gets_cores)
      expect_true(
          "auto threads: chains alone time the loop and run it on a "
          "team (" +
              std::to_string(sequential_delta.team) + " team, " +
              std::to_string(sequential_delta.auto_declined) + " declined)",
          timed(sequential_delta) && sequential_delta.team > 0 &&
              sequential_delta.auto_declined == 0);
  } else {
    expect_true("auto threads: a build without threads never times the loop",
                quiet(auto_delta) && quiet(sequential_delta));
  }
}

void test_reduce_sum_threads() {
  // Validate counts before parsing, even without an embedded compiler.
  char err[8192]{};
  stanli_model_opts model_opts;
  stanli_model_opts_init(&model_opts);
  expect_true("model options default to auto threads per chain",
              model_opts.threads_per_chain == STANLI_THREADS_PER_CHAIN_AUTO);
  model_opts.threads_per_chain = -1;
  auto* invalid =
      stanli_model_new_with_opts("", "{}", &model_opts, err, sizeof err);
  expect_true(
      "negative within-chain thread count rejected",
      invalid == nullptr &&
          std::string(err).find("threads_per_chain") != std::string::npos);
  stanli_model_free(invalid);
  const std::string mir = slurp("tests/fixtures/reduce_sum_bindings.mir");
  std::string data = "{\"N\":100000,\"y\":[0.5";
  for (int i = 1; i < 100000; ++i) data += ",0.5";
  data += "]}";
  auto* serial = stanli_model_new_with_opts(mir.c_str(), data.c_str(), nullptr,
                                            err, sizeof err);
  model_opts.threads_per_chain = 4;
  auto* parallel = stanli_model_new_with_opts(mir.c_str(), data.c_str(),
                                              &model_opts, err, sizeof err);
  expect_true("serial ABI reduction construction", serial != nullptr);
  if (!stanli_thread_safe()) {
    expect_true("nonthreaded ABI rejects workers",
                parallel == nullptr &&
                    std::string(err).find("thread-safe") != std::string::npos);
    stanli_model_free(serial);
    stanli_model_free(parallel);
    return;
  }
  expect_true("threaded ABI reduction construction", parallel != nullptr);
  if (serial && parallel) {
    // The partition does not depend on threads_per_chain, so a one-thread
    // model retains the same reduction and runs its chunks in order.
    expect_true("ABI one-thread model retains the reduction",
                stanli_reduce_sum_count(serial) == 1);
    expect_true("ABI retained native reduction",
                stanli_reduce_sum_count(parallel) == 1);
    expect_true("ABI accepted reduction has no refusal",
                stanli_n_reduce_sum_fallbacks(parallel) == 0 &&
                    stanli_reduce_sum_fallback(parallel, 0) == nullptr);
    double q = 0.2, slp = 0, plp = 0, sg = 0, pg = 0;
    expect_true("ABI serial gradient succeeds",
                abi9_grad(serial, &q, &slp, &sg) == 0);
    expect_true("ABI threaded gradient succeeds",
                abi9_grad(parallel, &q, &plp, &pg) == 0);
    expect_true("ABI reduction density does not depend on threads", plp == slp);
    expect_true("ABI reduction gradient does not depend on threads", pg == sg);
    expect_near("ABI reduction analytic gradient", pg, 50000 - 100001 * q);
    stanli_sample_opts opts;
    stanli_sample_opts_init(&opts);
    opts.chains = 2;
    opts.warmup = 20;
    opts.samples = 5;
    opts.max_depth = 5;
    opts.num_threads = 2;
    std::vector<double> a(10), b(10);
    expect_true(
        "ABI threaded sampling",
        abi9_sample_multi_metric(parallel, &opts, nullptr, 0, a.data(), nullptr,
                                 nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, nullptr, err, sizeof err) == 0);
    opts.num_threads = 1;
    expect_true(
        "ABI repeated sampling",
        abi9_sample_multi_metric(parallel, &opts, nullptr, 0, b.data(), nullptr,
                                 nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, nullptr, err, sizeof err) == 0);
    expect_true("ABI chain scheduling preserves draws", a == b);
    // The model-owned team must still be live after sampling destroys clones.
    expect_true("ABI team survives sample return",
                abi9_grad(parallel, &q, &plp, &pg) == 0);
    expect_near("ABI post-sampling gradient", pg, sg);
  }
  stanli_model_free(serial);
  stanli_model_free(parallel);

  // A reduction that stays serial has a reason, and the note gives it.
  auto* single = stanli_model_new_with_opts(
      mir.c_str(), "{\"N\":1,\"y\":[0.5]}", &model_opts, err, sizeof err);
  expect_true("single-element reduction builds", single != nullptr);
  if (single == nullptr) return;
  expect_true("single-element reduction stays serial",
              stanli_reduce_sum_count(single) == 0 &&
                  stanli_n_reduce_sum_fallbacks(single) == 1);
  stanli_sample_opts opts;
  stanli_sample_opts_init(&opts);
  opts.chains = 1;
  opts.warmup = 10;
  opts.samples = 10;
  std::vector<double> draws(10);
  MessageCapture note;
  int rc = 1;
  collect_message(note, [&] {
    rc = abi9_sample_multi_metric(single, &opts, nullptr, 100, draws.data(),
                                  nullptr, nullptr, nullptr, nullptr, nullptr,
                                  nullptr, nullptr, nullptr, err, sizeof err);
  });
  expect_true("single-element reduction samples", rc == 0);
  expect_true("threads note names why the reduction is serial",
              count_containing(
                  note,
                  "Note: threads_per_chain = 4 has no effect on this "
                  "model, because its reduce_sum calls run on one "
                  "thread (partial: slice has at most one element).") == 1);
  expect_true("threads note does not deny the reduce_sum call",
              count_containing(note, "has no reduce_sum call") == 0);
  stanli_model_free(single);
}

// A continued run is the same run: 1000 + 1000 transitions reproduce 2000 in
// one go, draws, sampler columns and generated quantities, because the
// record carries the position, the RNG after the last generated quantities,
// the step size and the post-warmup transition count.
struct ResumeRun {
  int rc = -1;
  std::string err;
  int64_t rows = 0;
  std::vector<double> draws, stats, values, step, inv;
  std::vector<uint8_t> resume;
  std::vector<int64_t> progress_iterations, progress_totals;
};

void record_progress(int32_t, int64_t iteration, int64_t total, int32_t,
                     int64_t, int64_t, void* user) {
  auto* run = static_cast<ResumeRun*>(user);
  run->progress_iterations.push_back(iteration);
  run->progress_totals.push_back(total);
}

ResumeRun resume_run(stanli_model* m, const stanli_sample_opts& opts,
                     int metric, const std::vector<double>* inv_metric,
                     const std::vector<uint8_t>* resume_in, int refresh = 0) {
  ResumeRun r;
  const int64_t n = stanli_n_unconstrained(m);
  const int64_t width = stanli_wa_n_columns(m);
  const size_t record = stanli_resume_size(m);
  const int64_t metric_len = metric == STANLI_METRIC_DENSE ? n * n : n;
  stanli_sample_opts o = opts;
  std::vector<const uint8_t*> in_ptrs;
  std::vector<size_t> in_lens;
  if (resume_in != nullptr) {
    for (int c = 0; c < o.chains; ++c) {
      in_ptrs.push_back(resume_in->data() + (size_t)c * record);
      in_lens.push_back(record);
    }
    o.resume_in = in_ptrs.data();
    o.resume_in_len = in_lens.data();
  }
  r.resume.assign((size_t)o.chains * record, 0);
  o.resume_out = r.resume.data();
  r.rows = stanli_n_stored_draws(&o);
  r.draws.assign((size_t)(o.chains * r.rows * n), -1.0);
  r.stats.assign((size_t)(o.chains * r.rows * STANLI_N_SAMPLER_COLS), -1.0);
  r.values.assign((size_t)(o.chains * r.rows * width), -1.0);
  r.step.assign((size_t)o.chains, -1.0);
  r.inv.assign((size_t)(o.chains * metric_len), -1.0);
  stanli_metric_opts mo;
  stanli_metric_opts_init(&mo);
  mo.metric = metric;
  if (inv_metric != nullptr) {
    mo.inv_metric = inv_metric->data();
    mo.adapt_engaged = 0;
  }
  mo.adapted_step_size = r.step.data();
  mo.adapted_inv_metric = r.inv.data();
  char err[4096]{};
  r.rc = abi9_sample_multi_metric(
      m, &o, &mo, refresh, r.draws.data(), r.stats.data(), r.values.data(),
      refresh > 0 ? record_progress : nullptr, &r, nullptr, nullptr, nullptr,
      nullptr, err, sizeof err);
  r.err = err;
  return r;
}

// Chain c's rows of `first` followed by its rows of `second`.
std::vector<double> concat_chains(const std::vector<double>& first,
                                  int64_t first_rows,
                                  const std::vector<double>& second,
                                  int64_t second_rows, int chains,
                                  int64_t width) {
  std::vector<double> out;
  for (int c = 0; c < chains; ++c) {
    out.insert(out.end(), first.begin() + c * first_rows * width,
               first.begin() + (c + 1) * first_rows * width);
    out.insert(out.end(), second.begin() + c * second_rows * width,
               second.begin() + (c + 1) * second_rows * width);
  }
  return out;
}

bool same_bits(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), sizeof(double) * a.size()) == 0;
}

void expect_resume_matches_one_run(stanli_model* m, int metric, int threads,
                                   int thin, bool save_warmup) {
  const std::string label =
      std::string(metric == STANLI_METRIC_DENSE ? "dense" : "diag") +
      " threads " + std::to_string(threads) + " thin " + std::to_string(thin) +
      (save_warmup ? " save_warmup" : "");
  stanli_sample_opts opts;
  stanli_sample_opts_init(&opts);
  opts.seed = 11;
  opts.chains = 2;
  opts.warmup = 200;
  opts.thin = thin;
  opts.save_warmup = save_warmup ? 1 : 0;
  opts.num_threads = threads;
  const int64_t n = stanli_n_unconstrained(m);
  const int64_t width = stanli_wa_n_columns(m);

  stanli_sample_opts whole = opts;
  whole.samples = 41;
  const ResumeRun one = resume_run(m, whole, metric, nullptr, nullptr);
  stanli_sample_opts head = opts;
  head.samples = 20;
  const ResumeRun first = resume_run(m, head, metric, nullptr, nullptr);
  stanli_sample_opts tail = opts;
  tail.warmup = 0;
  tail.save_warmup = 0;
  tail.samples = 21;
  const ResumeRun second =
      resume_run(m, tail, metric, &first.inv, &first.resume, 10);
  expect_true(
      "resume " + label + ": runs succeed: " + one.err + first.err + second.err,
      one.rc == 0 && first.rc == 0 && second.rc == 0);
  if (one.rc != 0 || first.rc != 0 || second.rc != 0) return;
  expect_true("resume " + label + ": stored rows add up",
              first.rows + second.rows == one.rows);
  expect_true("resume " + label + ": draws match one run bitwise",
              same_bits(concat_chains(first.draws, first.rows, second.draws,
                                      second.rows, opts.chains, n),
                        one.draws));
  expect_true(
      "resume " + label + ": sampler columns match one run bitwise",
      same_bits(concat_chains(first.stats, first.rows, second.stats,
                              second.rows, opts.chains, STANLI_N_SAMPLER_COLS),
                one.stats));
  expect_true(
      "resume " + label + ": generated quantities match one run bitwise",
      same_bits(concat_chains(first.values, first.rows, second.values,
                              second.rows, opts.chains, width),
                one.values));
  expect_true("resume " + label + ": the final record matches one run's",
              second.resume == one.resume);
  expect_true("resume " + label + ": the step size is carried",
              same_bits(second.step, one.step));
  // Progress continues the numbering: sampling resumes at transition 21 of
  // 41, and the refresh schedule is the one-run schedule.
  expect_true("resume " + label + ": progress continues the numbering",
              !second.progress_iterations.empty() &&
                  second.progress_iterations.front() == 21 &&
                  second.progress_iterations.back() == 41 &&
                  second.progress_totals.front() == 41);
  bool on_schedule = true;
  for (size_t i = 0; i < second.progress_iterations.size(); ++i)
    on_schedule = on_schedule && (second.progress_iterations[i] == 21 ||
                                  second.progress_iterations[i] == 41 ||
                                  second.progress_iterations[i] % 10 == 0);
  expect_true("resume " + label + ": refresh counts across the seam",
              on_schedule);
}

void expect_resume() {
  const std::string mir = slurp("tests/fixtures/resume_gq_rng.mir");
  const char* data = R"({"N":5,"y":[0.3,-1.2,2.1,0.8,1.5]})";
  char err[8192]{};
  stanli_model* m =
      stanli_model_new_with_opts(mir.c_str(), data, nullptr, err, sizeof err);
  expect_true(std::string("resume model builds: ") + err, m != nullptr);
  if (m == nullptr) return;
  const int64_t n = stanli_n_unconstrained(m);
  expect_true("resume record has a size", stanli_resume_size(m) > 8 * n);

  stanli_sample_opts defaults;
  stanli_sample_opts_init(&defaults);
  expect_true("resume fields default to null",
              defaults.resume_in == nullptr &&
                  defaults.resume_in_len == nullptr &&
                  defaults.resume_out == nullptr);

  const int threads = stanli_thread_safe() ? 2 : 1;
  for (int metric : {STANLI_METRIC_DIAG, STANLI_METRIC_DENSE}) {
    expect_resume_matches_one_run(m, metric, 1, 1, false);
    expect_resume_matches_one_run(m, metric, threads, 1, false);
    expect_resume_matches_one_run(m, metric, 1, 3, false);
  }
  expect_resume_matches_one_run(m, STANLI_METRIC_DIAG, threads, 3, true);

  stanli_sample_opts opts;
  stanli_sample_opts_init(&opts);
  opts.seed = 5;
  opts.chains = 2;
  opts.warmup = 100;
  opts.samples = 10;
  const ResumeRun base =
      resume_run(m, opts, STANLI_METRIC_DIAG, nullptr, nullptr);
  expect_true("resume base run succeeds: " + base.err, base.rc == 0);
  if (base.rc != 0) {
    stanli_model_free(m);
    return;
  }

  stanli_sample_opts more = opts;
  more.warmup = 0;
  more.thin = 3;
  more.samples = 10;
  {
    const size_t record = stanli_resume_size(m);
    const uint8_t* ptrs[2] = {base.resume.data(), base.resume.data() + record};
    const size_t lens[2] = {record, record};
    stanli_sample_opts o = more;
    o.resume_in = ptrs;
    o.resume_in_len = lens;
    // Transitions 10..19 keep 12, 15 and 18.
    expect_true("stored rows count from the record's offset",
                stanli_n_stored_draws(&o) == 3);
  }

  stanli_sample_opts warm = more;
  warm.warmup = 10;
  const ResumeRun warmed =
      resume_run(m, warm, STANLI_METRIC_DIAG, &base.inv, &base.resume);
  expect_true("resume with warmup is refused: " + warmed.err,
              warmed.rc != 0 && warmed.err.find("warmup") != std::string::npos);

  stanli_model* other = stanli_model_new_with_opts(
      mir.c_str(), R"({"N":5,"y":[0.3,-1.2,2.1,0.8,9.5]})", nullptr, err,
      sizeof err);
  expect_true("resume other-data model builds", other != nullptr);
  if (other != nullptr) {
    const ResumeRun mismatched =
        resume_run(other, more, STANLI_METRIC_DIAG, &base.inv, &base.resume);
    expect_true(
        "resume on different data is refused: " + mismatched.err,
        mismatched.rc != 0 && mismatched.err.find("different model or data") !=
                                  std::string::npos);
    stanli_model_free(other);
  }

  stanli_model* wider = stanli_model_new_with_opts(
      slurp("tests/fixtures/gq_scalar_rng_container_guard.mir").c_str(), "{}",
      nullptr, err, sizeof err);
  stanli_model* narrower = stanli_model_new_with_opts(
      slurp("tests/fixtures/gq_scalar_rng.mir").c_str(), "{}", nullptr, err,
      sizeof err);
  expect_true("resume other models build",
              wider != nullptr && narrower != nullptr);
  if (wider != nullptr && narrower != nullptr) {
    expect_true("the other model has as many parameters",
                stanli_n_unconstrained(wider) == n);
    const ResumeRun other_model =
        resume_run(wider, more, STANLI_METRIC_DIAG, &base.inv, &base.resume);
    expect_true("resume on a different model is refused: " + other_model.err,
                other_model.rc != 0 &&
                    other_model.err.find("different model or data") !=
                        std::string::npos);
    const std::vector<double> one_inv(2, 1.0);
    const ResumeRun other_size =
        resume_run(narrower, more, STANLI_METRIC_DIAG, &one_inv, &base.resume);
    expect_true(
        "resume on a model of another size is refused: " + other_size.err,
        other_size.rc != 0 && other_size.err.find("unconstrained parameters") !=
                                  std::string::npos);
  }
  if (wider != nullptr) stanli_model_free(wider);
  if (narrower != nullptr) stanli_model_free(narrower);

  std::vector<uint8_t> bad_version = base.resume;
  bad_version[4] ^= 0x7f;
  // A later format may put anything where this one keeps the offset.
  for (size_t c = 0; c < 2; ++c)
    std::memset(bad_version.data() + c * stanli_resume_size(m) + 24, 0xff, 8);
  const ResumeRun versioned =
      resume_run(m, more, STANLI_METRIC_DIAG, &base.inv, &bad_version);
  expect_true(
      "resume with an unknown version is refused: " + versioned.err,
      versioned.rc != 0 && versioned.err.find("version") != std::string::npos);

  {
    const size_t record = stanli_resume_size(m);
    const uint8_t* ptrs[2] = {base.resume.data(), base.resume.data() + record};
    size_t lens[2] = {record - 1, record};
    stanli_sample_opts o = more;
    o.resume_in = ptrs;
    o.resume_in_len = lens;
    const int64_t rows = stanli_n_stored_draws(&o);
    std::vector<double> d((size_t)(2 * (rows > 0 ? rows : 1) * n));
    char e[1024]{};
    const int rc = abi9_sample_multi_metric(
        m, &o, nullptr, 0, d.data(), nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, e, sizeof e);
    expect_true(std::string("resume with a short record is refused: ") + e,
                rc != 0 && std::strstr(e, "bytes") != nullptr);

    std::vector<double> starts((size_t)(2 * n), 0.0);
    lens[0] = record;
    o.inits = starts.data();
    e[0] = '\0';
    const int rc_inits = abi9_sample_multi_metric(
        m, &o, nullptr, 0, d.data(), nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, e, sizeof e);
    expect_true(std::string("resume with inits is refused: ") + e,
                rc_inits != 0 && std::strstr(e, "inits") != nullptr);
  }
  stanli_model_free(m);
}

void expect_metric_options() {
  char err[8192]{};
  stanli_model* model = stanli_model_new_with_opts(
      slurp("tests/fixtures/gq_scalar_rng_container_guard.mir").c_str(), "{}",
      nullptr, err, sizeof err);
  expect_true("metric model builds", model != nullptr);
  if (model == nullptr) return;
  const int64_t n = stanli_n_unconstrained(model);
  expect_true("metric model has two parameters", n == 2);

  stanli_sample_opts opts;
  stanli_sample_opts_init(&opts);
  opts.seed = 3;
  opts.chains = 2;
  opts.warmup = 300;
  opts.samples = 20;
  const int64_t rows = stanli_n_stored_draws(&opts);
  const size_t n_draws = (size_t)(opts.chains * rows * n);
  const size_t n_stats = (size_t)(opts.chains * rows * STANLI_N_SAMPLER_COLS);

  stanli_metric_opts dm;
  stanli_metric_opts_init(&dm);
  expect_true("metric defaults",
              dm.metric == STANLI_METRIC_DIAG && dm.inv_metric == nullptr &&
                  dm.step_size == 1.0 && dm.adapt_engaged == 1 &&
                  dm.adapt_metric == 1 && dm.adapted_step_size == nullptr &&
                  dm.adapted_inv_metric == nullptr);

  std::vector<double> want_draws(n_draws), want_stats(n_stats);
  err[0] = '\0';
  int rc = abi9_sample_multi_metric(
      model, &opts, nullptr, 0, want_draws.data(), want_stats.data(), nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
  expect_true("metric reference run succeeds", rc == 0);

  std::vector<double> draws(n_draws, -1.0), stats(n_stats, -1.0);
  err[0] = '\0';
  rc = abi9_sample_multi_metric(
      model, &opts, &dm, 0, draws.data(), stats.data(), nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
  expect_true("default metric options succeed", rc == 0);
  expect_true("default metric options reproduce write_array bitwise",
              draws == want_draws && stats == want_stats);

  std::vector<double> inv(opts.chains * n * n);
  for (int64_t c = 0; c < opts.chains; ++c) {
    inv[(size_t)(c * 4 + 0)] = 2.0;
    inv[(size_t)(c * 4 + 1)] = 0.5;
    inv[(size_t)(c * 4 + 2)] = 0.5;
    inv[(size_t)(c * 4 + 3)] = 1.5;
  }
  std::vector<double> step(opts.chains, -1.0), adapted(inv.size(), -1.0);
  stanli_metric_opts dense = dm;
  dense.metric = STANLI_METRIC_DENSE;
  dense.inv_metric = inv.data();
  dense.adapted_step_size = step.data();
  dense.adapted_inv_metric = adapted.data();
  err[0] = '\0';
  rc = abi9_sample_multi_metric(
      model, &opts, &dense, 0, draws.data(), stats.data(), nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
  expect_true(
      std::string("dense metric with a starting inverse metric: ") + err,
      rc == 0);
  bool sized = true;
  for (int64_t c = 0; c < opts.chains; ++c) {
    sized = sized && step[(size_t)c] > 0 && std::isfinite(step[(size_t)c]);
    const double* m = adapted.data() + c * 4;
    sized = sized && m[0] > 0 && m[3] > 0 && std::fabs(m[1] - m[2]) < 1e-12 &&
            m[0] * m[3] - m[1] * m[2] > 0;
  }
  expect_true("dense metric reports positive step sizes and SPD matrices",
              sized);
  expect_true("dense metric adapts away from the starting matrix",
              adapted[0] != inv[0] || adapted[1] != inv[1]);

  std::vector<double> diag_adapted((size_t)(opts.chains * n), -1.0);
  stanli_metric_opts diag = dm;
  diag.adapted_inv_metric = diag_adapted.data();
  rc = abi9_sample_multi_metric(
      model, &opts, &diag, 0, draws.data(), stats.data(), nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
  expect_true("diag metric reports n values per chain",
              rc == 0 && std::all_of(diag_adapted.begin(), diag_adapted.end(),
                                     [](double x) { return x > 0; }));

  std::vector<double> unit_adapted(4, -1.0);
  stanli_metric_opts unit = dm;
  unit.metric = STANLI_METRIC_UNIT;
  unit.adapted_inv_metric = unit_adapted.data();
  rc = abi9_sample_multi_metric(
      model, &opts, &unit, 0, draws.data(), stats.data(), nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
  expect_true("unit metric writes no inverse metric",
              rc == 0 && std::all_of(unit_adapted.begin(), unit_adapted.end(),
                                     [](double x) { return x == -1.0; }));

  std::vector<double> fixed_step(opts.chains, -1.0);
  stanli_metric_opts fixed = dm;
  fixed.step_size = 0.25;
  fixed.adapt_engaged = 0;
  fixed.adapted_step_size = fixed_step.data();
  rc = abi9_sample_multi_metric(
      model, &opts, &fixed, 0, draws.data(), stats.data(), nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
  bool constant = rc == 0;
  for (int64_t c = 0; c < opts.chains; ++c) {
    constant = constant && fixed_step[(size_t)c] == 0.25;
    for (int64_t i = 0; i < rows; ++i)
      constant =
          constant &&
          stats[(size_t)((c * rows + i) * STANLI_N_SAMPLER_COLS + 2)] == 0.25;
  }
  expect_true("adapt off keeps the supplied step size throughout", constant);

  {
    std::vector<double> kept_step(opts.chains, -1.0),
        kept((size_t)(opts.chains * n * n), -1.0);
    stanli_metric_opts step_only = dense;
    step_only.adapt_metric = 0;
    step_only.adapted_step_size = kept_step.data();
    step_only.adapted_inv_metric = kept.data();
    err[0] = '\0';
    rc = abi9_sample_multi_metric(
        model, &opts, &step_only, 0, draws.data(), stats.data(), nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
    expect_true(std::string("dense step-size-only adaptation: ") + err,
                rc == 0);
    expect_true("step-size-only keeps a dense inverse metric bitwise",
                kept == inv);
    bool moved = true;
    for (int64_t c = 0; c < opts.chains; ++c)
      moved = moved && kept_step[(size_t)c] != dense.step_size &&
              kept_step[(size_t)c] > 0 && std::isfinite(kept_step[(size_t)c]);
    expect_true("step-size-only still adapts the step size", moved);
    bool constant_after = true;
    for (int64_t c = 0; c < opts.chains; ++c)
      for (int64_t i = 0; i < rows; ++i)
        constant_after =
            constant_after &&
            stats[(size_t)((c * rows + i) * STANLI_N_SAMPLER_COLS + 2)] ==
                kept_step[(size_t)c];
    expect_true("step-size-only samples at the adapted step size",
                constant_after);

    std::vector<double> diag_inv((size_t)(opts.chains * n));
    for (size_t i = 0; i < diag_inv.size(); ++i) diag_inv[i] = 0.5 + 0.25 * i;
    std::vector<double> diag_kept(diag_inv.size(), -1.0);
    stanli_metric_opts diag_step_only = dm;
    diag_step_only.adapt_metric = 0;
    diag_step_only.inv_metric = diag_inv.data();
    diag_step_only.adapted_step_size = kept_step.data();
    diag_step_only.adapted_inv_metric = diag_kept.data();
    rc = abi9_sample_multi_metric(
        model, &opts, &diag_step_only, 0, draws.data(), stats.data(), nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
    expect_true("diag step-size-only keeps a supplied diagonal bitwise",
                rc == 0 && diag_kept == diag_inv);

    std::fill(diag_kept.begin(), diag_kept.end(), -1.0);
    diag_step_only.inv_metric = nullptr;
    rc = abi9_sample_multi_metric(
        model, &opts, &diag_step_only, 0, draws.data(), stats.data(), nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
    expect_true("diag step-size-only with no metric keeps the identity",
                rc == 0 && std::all_of(diag_kept.begin(), diag_kept.end(),
                                       [](double x) { return x == 1.0; }));

    std::vector<double> a_draws(n_draws), b_draws(n_draws), a_stats(n_stats),
        b_stats(n_stats);
    const auto same_draws = [&](const stanli_metric_opts& a,
                                const stanli_metric_opts& b) {
      const int ra = abi9_sample_multi_metric(
          model, &opts, &a, 0, a_draws.data(), a_stats.data(), nullptr, nullptr,
          nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
      const int rb = abi9_sample_multi_metric(
          model, &opts, &b, 0, b_draws.data(), b_stats.data(), nullptr, nullptr,
          nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
      return ra == 0 && rb == 0 && a_draws == b_draws && a_stats == b_stats;
    };
    stanli_metric_opts unit_off = unit;
    unit_off.adapted_inv_metric = nullptr;
    stanli_metric_opts unit_on = unit_off;
    unit_off.adapt_metric = 0;
    expect_true("adapt_metric is a no-op with the unit metric",
                same_draws(unit_off, unit_on));
    stanli_metric_opts fixed_off = fixed;
    fixed_off.adapted_step_size = nullptr;
    stanli_metric_opts fixed_on = fixed_off;
    fixed_off.adapt_metric = 0;
    expect_true("adapt_metric is a no-op without adaptation",
                same_draws(fixed_off, fixed_on));
  }

  std::vector<double> bad = inv;
  bad[0] = -1.0;
  bad[3] = -1.0;
  stanli_metric_opts nonspd = dm;
  nonspd.metric = STANLI_METRIC_DENSE;
  nonspd.inv_metric = bad.data();
  err[0] = '\0';
  rc = abi9_sample_multi_metric(
      model, &opts, &nonspd, 0, draws.data(), stats.data(), nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
  expect_true(
      "a non positive definite inverse metric fails with Stan's message",
      rc != 0 && std::strstr(err, "positive definite") != nullptr);
  expect_true("an invalid metric fails once, before any chain runs",
              std::strstr(err, "chain ") == nullptr);

  stanli_metric_opts bad_step = dm;
  bad_step.step_size = 0.0;
  err[0] = '\0';
  rc = abi9_sample_multi_metric(
      model, &opts, &bad_step, 0, draws.data(), stats.data(), nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
  expect_true("a zero step size is rejected",
              rc != 0 && std::strstr(err, "step_size") != nullptr);

  stanli_metric_opts bad_kind = dm;
  bad_kind.metric = 7;
  err[0] = '\0';
  rc = abi9_sample_multi_metric(
      model, &opts, &bad_kind, 0, draws.data(), stats.data(), nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
  expect_true("an unknown metric kind is rejected",
              rc != 0 && std::strstr(err, "metric") != nullptr);
  stanli_model_free(model);
}

void test_source_include_paths() {
  char err[8192]{};
  expect_true("null include array is rejected",
              abi9_stan_to_mir_with_opts("model {}", nullptr, 1, err,
                                         sizeof err) == nullptr);
  expect_true("null include array names the error",
              std::strstr(err, "include_paths") != nullptr);
  const char* null_path[] = {nullptr};
  expect_true("null include element is rejected",
              abi9_stan_to_mir_with_opts("model {}", null_path, 1, err,
                                         sizeof err) == nullptr);
  if (!stanli_has_embedded_stanc()) return;

  // Enough copied path strings to collect while marshalling under a small
  // OCaml minor heap. All arguments must remain live until the callback ends.
  const std::vector<const char*> paths(1024, "tests/compiler");
  const char* code = "#include portable_include.stan\n";
  char* mir = abi9_stan_to_mir_with_opts(code, paths.data(), paths.size(), err,
                                         sizeof err);
  expect_true(std::string("embedded nested includes: ") + err, mir != nullptr);
  if (mir) {
    stanli_model* model =
        stanli_model_new_with_opts(mir, "{}", nullptr, err, sizeof err);
    stanli_string_free(mir);
    expect_true(std::string("included MIR loads: ") + err, model != nullptr);
    if (model) {
      double q = 0.5, lp = 0, grad = 0;
      expect_true("included gradient succeeds",
                  abi9_grad(model, &q, &lp, &grad) == 0);
      expect_true("included gradient is exact", grad == -0.5);
      stanli_model_free(model);
    }
  }
  mir = abi9_stan_to_mir_with_opts(code, nullptr, 0, err, sizeof err);
  expect_true("include paths do not leak between calls", mir == nullptr);
  stanli_string_free(mir);
  expect_true("missing include keeps its filename",
              std::strstr(err, "portable_include.stan") != nullptr);
  mir = abi9_stan_to_mir_with_opts("model {}", nullptr, 0, err, sizeof err);
  expect_true("compiler recovers after include error", mir != nullptr);
  stanli_string_free(mir);

  // multinma's model as shipped, with its eleven /include/ files, against the
  // flattened copy in the corpus.
  const std::string data = slurp("tests/multinma/multinma_smoking_re.json");
  const char* multinma_paths[] = {"tests/multinma/unflattened"};
  const std::string sources[] = {
      slurp("tests/multinma/unflattened/binomial_1par.stan"),
      slurp("tests/multinma/multinma_smoking_re.stan")};
  std::vector<double> lp(2), grads[2];
  for (int i = 0; i < 2; ++i) {
    char* m = abi9_stan_to_mir_with_opts(sources[i].c_str(), multinma_paths,
                                         i == 0 ? 1 : 0, err, sizeof err);
    expect_true(std::string("multinma compiles: ") + err, m != nullptr);
    if (!m) return;
    stanli_model* model =
        stanli_model_new_with_opts(m, data.c_str(), nullptr, err, sizeof err);
    stanli_string_free(m);
    expect_true(std::string("multinma loads: ") + err, model != nullptr);
    if (!model) return;
    std::vector<double> q(stanli_n_unconstrained(model));
    for (size_t j = 0; j < q.size(); ++j) q[j] = 0.1 * (j % 5) - 0.2;
    grads[i].resize(q.size());
    expect_true("multinma gradient succeeds",
                abi9_grad(model, q.data(), &lp[i], grads[i].data()) == 0);
    stanli_model_free(model);
  }
  expect_true("unflattened multinma matches the flattened corpus model",
              lp[0] == lp[1] && grads[0] == grads[1] && !grads[0].empty());
}

// parallel_blas is off by default, and a model built with it gives the same
// gradient as one without when no op of it is large enough for Accelerate.
void test_parallel_blas_option() {
  stanli_model_opts defaults;
  stanli_model_opts_init(&defaults);
  expect_true("opts default parallel_blas off", defaults.parallel_blas == 0);
  if (!stanli_has_embedded_stanc()) return;
  char err[8192]{};
  const std::string code = slurp("tests/compiler/portable_fast_math.stan");
  const char* data = "{\"N\":4,\"x\":[1,2,3,4],\"y\":[1.1,1.9,3.2,3.9]}";
  stanli_model_opts on = defaults;
  on.parallel_blas = 1;
  stanli_model* a =
      abi9_model_new_from_stan(code.c_str(), data, &defaults, err, sizeof err);
  stanli_model* b =
      abi9_model_new_from_stan(code.c_str(), data, &on, err, sizeof err);
  expect_true(std::string("model with parallel_blas: ") + err, b != nullptr);
  if (a && b) {
    const double q[3] = {0.3, 0.7, -0.2};
    double lp_a = 0, lp_b = 0, g_a[3]{}, g_b[3]{};
    expect_true("grad default", abi9_grad(a, q, &lp_a, g_a) == 0);
    expect_true("grad parallel_blas", abi9_grad(b, q, &lp_b, g_b) == 0);
    expect_true("parallel_blas leaves a small model's lp alone", lp_a == lp_b);
    for (int i = 0; i < 3; ++i)
      expect_true("parallel_blas leaves a small model's gradient alone",
                  g_a[i] == g_b[i]);
  }
  stanli_model_free(a);
  stanli_model_free(b);
}

// stanli_bridgestan_data builds the payload bs_model_construct reads, from
// data as a structure: non-finite tokens survive, and a manifest already in
// the data is replaced rather than duplicated.
// Chains that share one write_array executor produce the same generated
// quantities as chains that each have a copy. Output depends only on the
// draw and the chain's RNG, not on which draws the executor ran before.
void test_shared_write_array_executor() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  char err[4096]{};
  const std::string mir = slurp("tests/fixtures/gqrng_vector.mir");
  stanli_model* model = stanli_model_new_with_opts(mir.c_str(), R"({"K":4})",
                                                   nullptr, err, sizeof err);
  expect_true("shared write_array: model builds", model != nullptr);
  if (model == nullptr) return;
  stanli_sample_opts opts;
  stanli_sample_opts_init(&opts);
  opts.seed = 11;
  opts.chains = 4;
  opts.warmup = 30;
  opts.samples = 30;
  opts.num_threads = stanli_thread_safe() ? 4 : 1;
  const int64_t rows = stanli_n_stored_draws(&opts);
  const int64_t n = stanli_n_unconstrained(model);
  const int64_t w = stanli_wa_n_columns(model);
  const auto run = [&](const char* share, std::vector<double>* draws,
                       std::vector<double>* values) {
    test_setenv("STANLI_SHARE_WRITE_ARRAY", share);
    draws->assign((size_t)(opts.chains * rows * n), 0.0);
    values->assign((size_t)(opts.chains * rows * w), 0.0);
    const int rc = abi9_sample_multi_metric(
        model, &opts, nullptr, 0, draws->data(), nullptr, values->data(),
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
    test_unsetenv("STANLI_SHARE_WRITE_ARRAY");
    return rc;
  };
  std::vector<double> copied_draws, copied_values, shared_draws, shared_values;
  expect_true("shared write_array: copied run succeeds",
              run("0", &copied_draws, &copied_values) == 0);
  expect_true("shared write_array: shared run succeeds",
              run("1", &shared_draws, &shared_values) == 0);
  expect_true("shared write_array: draws match", shared_draws == copied_draws);
  expect_true("shared write_array: generated quantities match",
              shared_values == copied_values);
  stanli_model_free(model);
}

// Every stored row that sampling writes through write_array agrees with its
// own draw, in every build: sigma is the draw's constrained value, the
// deterministic columns have their known values, and the normal_rng column
// is standard normal in units of sigma. A row computed from another draw's
// executor state shows up as a wrong sigma.
void test_sampled_write_array_rows_match_draws() {
  char err[4096]{};
  const std::string mir = slurp("tests/fixtures/gqrng.mir");
  stanli_model* model = stanli_model_new_with_opts(mir.c_str(), R"({"N":3})",
                                                   nullptr, err, sizeof err);
  expect_true("sampled write_array: model builds", model != nullptr);
  if (model == nullptr) return;
  stanli_sample_opts opts;
  stanli_sample_opts_init(&opts);
  opts.seed = 11;
  opts.chains = 4;
  opts.warmup = 100;
  opts.samples = 100;
  opts.num_threads = stanli_thread_safe() ? 4 : 1;
  const int64_t rows = opts.chains * stanli_n_stored_draws(&opts);
  const int64_t n = stanli_n_unconstrained(model);
  const int64_t w = stanli_wa_n_columns(model);
  expect_true("sampled write_array: sigma, yrep, crep, branchy and p",
              n == 1 && w == 5);
  if (n != 1 || w != 5) {
    stanli_model_free(model);
    return;
  }
  std::vector<double> draws((size_t)(rows * n)), values((size_t)(rows * w));
  const int rc = abi9_sample_multi_metric(
      model, &opts, nullptr, 0, draws.data(), nullptr, values.data(), nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
  expect_true(std::string("sampled write_array: sampling succeeds: ") + err,
              rc == 0);
  double z_sum = 0, z_sum_sq = 0, crep_sum = 0;
  for (int64_t r = 0; r < rows; ++r) {
    const double sigma = std::exp(draws[(size_t)r]);
    const double* row = &values[(size_t)(r * w)];
    expect_near("sampled write_array: sigma is exp of the draw", row[0], sigma);
    const double z = row[1] / sigma;
    z_sum += z;
    z_sum_sq += z * z;
    expect_true("sampled write_array: crep is a binomial count",
                row[2] == std::floor(row[2]) && row[2] >= 0 && row[2] <= 3);
    crep_sum += row[2];
    expect_true("sampled write_array: branchy follows sigma",
                row[3] == (row[0] > 1 ? 1.0 : 0.0));
    expect_true("sampled write_array: p is 6", row[4] == 6.0);
  }
  const double mean = z_sum / (double)rows;
  const double variance = z_sum_sq / (double)rows - mean * mean;
  expect_true("sampled write_array: yrep over sigma has mean near 0",
              std::abs(mean) < 0.5);
  expect_true("sampled write_array: yrep over sigma has variance near 1",
              variance > 0.5 && variance < 1.7);
  expect_true("sampled write_array: crep averages near 1.5",
              std::abs(crep_sum / (double)rows - 1.5) < 0.4);

  // A caller that wants only the output rows passes no draws buffer, and
  // gets the same rows and sampler columns.
  std::vector<double> stats((size_t)(rows * STANLI_N_SAMPLER_COLS)),
      values_only((size_t)(rows * w)), stats_only(stats.size());
  abi9_sample_multi_metric(model, &opts, nullptr, 0, draws.data(), stats.data(),
                           values.data(), nullptr, nullptr, nullptr, nullptr,
                           nullptr, nullptr, err, sizeof err);
  const int rc_only = abi9_sample_multi_metric(
      model, &opts, nullptr, 0, nullptr, stats_only.data(), values_only.data(),
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
  expect_true(std::string("sampling without a draws buffer: ") + err,
              rc_only == 0 && values_only == values && stats_only == stats);
  stanli_model_free(model);
}

void test_build_id_names_the_abi() {
  const std::string want = "abi" + std::to_string(STANLI_ABI_VERSION) + "-";
  const std::string id = stanli_build_id();
  expect_true("build id " + id + " starts with " + want,
              id.rfind(want, 0) == 0);
}

// Inf with an exponent fails an assertion inside rapidjson. Each reader of
// caller JSON must refuse it with a parse error, in every build.
void test_inf_exponent_rejected() {
  const std::string mir = slurp("tests/fixtures/conj.mir");
  for (const char* bad :
       {"{\"y\": Infe1}", "{\"y\": -Infe0}", "{\"a\": -Infe0.0]}"}) {
    char err[8192]{};
    stanli_model* model =
        stanli_model_new_with_opts(mir.c_str(), bad, nullptr, err, sizeof err);
    expect_true(std::string("model data ") + bad + " refused: " + err,
                model == nullptr &&
                    std::strstr(err, "Error in JSON parsing") != nullptr);
    stanli_model_free(model);
    err[0] = '\0';
    char* payload =
        abi9_bridgestan_data(bad, mir.c_str(), "conj", err, sizeof err);
    expect_true(std::string("bridgestan payload ") + bad + " refused: " + err,
                payload == nullptr &&
                    std::strstr(err, "Error in JSON parsing") != nullptr);
    stanli_string_free(payload);
    char* bs_err = nullptr;
    bs_model* bs = bs_model_construct(bad, 1, &bs_err);
    expect_true(std::string("bs_model_construct ") + bad +
                    " refused: " + (bs_err ? bs_err : "(no message)"),
                bs == nullptr && bs_err != nullptr &&
                    std::strstr(bs_err, "Error in JSON parsing") != nullptr);
    bs_model_destruct(bs);
    bs_free_error_msg(bs_err);
  }
}

void test_bridgestan_data() {
  const std::string mir = slurp("tests/fixtures/conj.mir");
  const std::string conj = slurp("tests/fixtures/conj.json");
  const std::string data =
      "{\"__stanli\": {\"build_id\": \"old\"}, "
      "\"spare\": [NaN, Infinity, -Infinity], " +
      conj.substr(conj.find('{') + 1);
  char err[8192]{};
  char* payload =
      abi9_bridgestan_data(data.c_str(), mir.c_str(), "conj", err, sizeof err);
  expect_true(std::string("payload builds: ") + err, payload != nullptr);
  if (payload == nullptr) return;
  const std::string text = payload;
  stanli_string_free(payload);
  expect_true("the manifest is the first member",
              text.rfind("{\"__stanli\":", 0) == 0);
  expect_true("one manifest", text.find("__stanli", 3) == std::string::npos);
  expect_true("non-finite values survive",
              text.find("[NaN,Infinity,-Infinity]") != std::string::npos);
  char* bs_err = nullptr;
  bs_model* m = bs_model_construct(text.c_str(), 1, &bs_err);
  expect_true(std::string("bs_model_construct accepts it: ") +
                  (bs_err != nullptr ? bs_err : ""),
              m != nullptr);
  if (m != nullptr) {
    expect_eq("payload name", bs_name(m), "conj");
    bs_model_destruct(m);
  }
  bs_free_error_msg(bs_err);

  expect_true("an array is not data",
              abi9_bridgestan_data("[1]", mir.c_str(), "x", err, sizeof err) ==
                      nullptr &&
                  std::strstr(err, "not a JSON object") != nullptr);
  payload =
      abi9_bridgestan_data(nullptr, mir.c_str(), nullptr, err, sizeof err);
  expect_true("null data is no data",
              payload != nullptr &&
                  std::strstr(payload, "\"name\":\"stanli_model\"") != nullptr);
  stanli_string_free(payload);
}

// stanli_model_bridgestan_data serializes the model's whitening (if any) into
// "__stanli"."whiten" so bs_model_construct reproduces plain,
// Cholesky-whitened, and low-rank-whitened models bitwise across gradient,
// constrain, and unconstrain.
void test_model_bridgestan_data_roundtrip() {
  const std::string mir = slurp("tests/fixtures/conj.mir");
  const std::string conj = slurp("tests/fixtures/conj.json");
  char err[8192]{};

  stanli_model* plain = stanli_model_new_with_opts(mir.c_str(), conj.c_str(),
                                                   nullptr, err, sizeof err);
  expect_true(std::string("plain model builds: ") + err, plain != nullptr);
  if (plain == nullptr) return;

  const int64_t n = stanli_n_unconstrained(plain);
  expect_true("conj has 2 unconstrained params", n == 2);

  // Null handle behaves like stanli_bridgestan_data.
  char* null_payload = stanli_model_bridgestan_data(
      nullptr, conj.c_str(), mir.c_str(), "conj_null", err, sizeof err);
  char* plain_ref = abi9_bridgestan_data(conj.c_str(), mir.c_str(), "conj_null",
                                         err, sizeof err);
  expect_true("null model handle matches stanli_bridgestan_data",
              null_payload != nullptr && plain_ref != nullptr &&
                  std::strcmp(null_payload, plain_ref) == 0);
  stanli_string_free(null_payload);
  stanli_string_free(plain_ref);

  const double q_hat[2] = {5.9, -0.31};
  const int64_t perm[2] = {1, 0};
  const int64_t col_ptr[3] = {0, 2, 3};
  const int64_t row_idx[3] = {0, 1, 1};
  const double values[3] = {1.35, -0.45, 0.82};
  stanli_model* w0 = abi9_model_whiten(plain, q_hat, n, perm, col_ptr, row_idx,
                                       values, 3, err, sizeof err);
  expect_true(std::string("whitened k=0 builds: ") + err, w0 != nullptr);

  const double c[2] = {1.2, 0.85};
  const double b[2] = {0.3, -0.4};
  const double w[2] = {0.5, 0.25};
  stanli_model* w0c =
      abi9_model_whiten_lowrank(plain, q_hat, n, perm, col_ptr, row_idx, values,
                                3, 0, c, nullptr, nullptr, err, sizeof err);
  expect_true(std::string("whitened k=0 with diagonal c builds: ") + err,
              w0c != nullptr);

  stanli_model* w1 =
      abi9_model_whiten_lowrank(plain, q_hat, n, perm, col_ptr, row_idx, values,
                                3, 1, c, b, w, err, sizeof err);
  expect_true(std::string("whitened k=1 builds: ") + err, w1 != nullptr);

  auto verify = [&](const std::string& label, stanli_model* m, bool whitened) {
    if (m == nullptr) return;
    char e[8192]{};
    char* payload = stanli_model_bridgestan_data(m, conj.c_str(), mir.c_str(),
                                                 label.c_str(), e, sizeof e);
    expect_true(label + ": payload builds: " + e, payload != nullptr);
    if (payload == nullptr) return;
    const bool has_whiten = std::strstr(payload, "\"whiten\":") != nullptr;
    expect_true(label + ": whiten key presence matches",
                has_whiten == whitened);

    char* bs_err = nullptr;
    bs_model* bs = bs_model_construct(payload, 1, &bs_err);
    stanli_string_free(payload);
    expect_true(label + ": bs_model_construct: " + (bs_err ? bs_err : ""),
                bs != nullptr);
    bs_free_error_msg(bs_err);
    bs_err = nullptr;
    if (bs == nullptr) return;

    expect_eq((label + ": bs_name").c_str(), bs_name(bs), label);
    expect_true(label + ": bs_param_unc_num", bs_param_unc_num(bs) == (int)n);
    const int n_con = bs_param_num(bs, false, false);
    expect_true(label + ": n_con matches",
                n_con == (int)stanli_n_constrained(m));

    const std::vector<std::vector<double>> pts = {
        {0.0, 0.0}, {0.35, -0.6}, {-1.1, 0.75}};
    for (const auto& z : pts) {
      double lp_c = 0.0, lp_bs = 0.0;
      std::vector<double> g_c((size_t)n), g_bs((size_t)n);
      expect_true(label + ": stanli_grad",
                  abi9_grad(m, z.data(), &lp_c, g_c.data()) == 0);
      expect_true(label + ": bs_log_density_gradient",
                  bs_log_density_gradient(bs, true, true, z.data(), &lp_bs,
                                          g_bs.data(), &bs_err) == 0);
      bs_free_error_msg(bs_err);
      bs_err = nullptr;
      expect_true(label + ": lp bitwise parity", same_bits({lp_c}, {lp_bs}));
      expect_true(label + ": grad bitwise parity", same_bits(g_c, g_bs));

      std::vector<double> th_c((size_t)n_con), th_bs((size_t)n_con);
      expect_true(label + ": stanli_constrain",
                  stanli_constrain(m, z.data(), th_c.data()) == 0);
      expect_true(label + ": bs_param_constrain",
                  bs_param_constrain(bs, false, false, z.data(), th_bs.data(),
                                     nullptr, &bs_err) == 0);
      bs_free_error_msg(bs_err);
      bs_err = nullptr;
      expect_true(label + ": constrain bitwise parity", same_bits(th_c, th_bs));

      std::vector<double> z_back((size_t)n);
      expect_true(
          label + ": bs_param_unconstrain",
          bs_param_unconstrain(bs, th_bs.data(), z_back.data(), &bs_err) == 0);
      bs_free_error_msg(bs_err);
      bs_err = nullptr;
      bool all_finite = true;
      double max_diff = 0.0;
      for (int64_t i = 0; i < n; ++i) {
        if (!std::isfinite(z_back[(size_t)i])) {
          all_finite = false;
        } else {
          max_diff =
              std::max(max_diff, std::abs(z_back[(size_t)i] - z[(size_t)i]));
        }
      }
      expect_true(label + ": unconstrain finite and round-trips z",
                  all_finite && max_diff < 1e-12);

      // Compare BridgeStan JSON unconstrain against native
      // stanli_unconstrain_inits.
      char init_json[256];
      std::snprintf(init_json, sizeof init_json,
                    "{\"mu_c\": %.17g, \"sigma\": %.17g}", th_c[0], th_c[1]);
      std::vector<double> z_native((size_t)n), z_bs_json((size_t)n);
      expect_true(label + ": stanli_unconstrain_inits",
                  abi9_unconstrain_inits(m, init_json, z_native.data(), e,
                                         sizeof e) == 0);
      expect_true(label + ": bs_param_unconstrain_json",
                  bs_param_unconstrain_json(bs, init_json, z_bs_json.data(),
                                            &bs_err) == 0);
      bs_free_error_msg(bs_err);
      bs_err = nullptr;
      expect_true(label + ": unconstrain_json matches native bitwise",
                  same_bits(z_native, z_bs_json));
    }
    bs_model_destruct(bs);
  };

  verify("conj_plain", plain, false);
  verify("conj_whiten_k0", w0, true);
  verify("conj_whiten_k0_diag", w0c, true);
  verify("conj_whiten_k1", w1, true);

  // Null MIR with a short error buffer truncates cleanly and NUL-terminates.
  char short_err[16];
  std::memset(short_err, 'X', sizeof short_err);
  expect_true("null MIR returns null",
              stanli_model_bridgestan_data(plain, "{}", nullptr, "x", short_err,
                                           sizeof short_err) == nullptr);
  expect_true("short error buffer is NUL-terminated and non-empty",
              short_err[sizeof short_err - 1] == '\0' &&
                  std::strlen(short_err) > 0 &&
                  std::strlen(short_err) < sizeof short_err);

  // Excessive JSON nesting depth is rejected cleanly.
  std::string deep = "{\"a\":";
  for (int i = 0; i < 300; ++i) deep += "[";
  deep += "1";
  for (int i = 0; i < 300; ++i) deep += "]";
  deep += "}";
  err[0] = '\0';
  expect_true(
      "excessive JSON nesting depth is refused",
      stanli_model_bridgestan_data(plain, deep.c_str(), mir.c_str(), "deep",
                                   err, sizeof err) == nullptr &&
          std::strstr(err, "nesting depth") != nullptr);

  stanli_model_free(w1);
  stanli_model_free(w0c);
  stanli_model_free(w0);
  stanli_model_free(plain);
}

struct Compilation {
  std::string mir, error;
  std::vector<std::pair<stanli_compiler_message_kind, std::string>> messages;
  bool ok = false;
};

Compilation compile(const std::string& code, const char* filename) {
  Compilation out;
  stanli_compilation* c = abi9_compile_stan(code.c_str(), filename, nullptr, 0);
  if (c == nullptr) return out;
  out.ok = stanli_compilation_mir(c) != nullptr;
  if (out.ok) out.mir = stanli_compilation_mir(c);
  if (stanli_compilation_error(c) != nullptr)
    out.error = stanli_compilation_error(c);
  for (int64_t i = 0; i < stanli_compilation_n_messages(c); ++i)
    out.messages.push_back({stanli_compilation_message_kind(c, i),
                            stanli_compilation_message(c, i)});
  stanli_compilation_free(c);
  return out;
}

// A starting value's shape follows the rule for data: the dims must match,
// apart from extents of 1, and any value with no elements stands in for a
// zero-size parameter, because R and numpy can only write [] for one.
// CmdStan's sampler accepts only the exact rank there. A zero-size parameter
// may also be left out. Each expected message is the one CmdStan 2.38
// printed for the same document.
void expect_init_shapes_follow_cmdstan() {
  if (!stanli_has_embedded_stanc()) return;
  const Compilation c = compile(
      "parameters { real s; matrix[2, 3] P; array[2] vector[3] av;"
      "  tuple(real, vector[2]) tp; array[2] tuple(real, vector[2]) atp;"
      "  vector[0] z; matrix[0, 3] Z; array[0] vector[3] a0;"
      "  array[2] vector[0] a20; }\n"
      "model { s ~ normal(0, 1); to_vector(P) ~ normal(0, 1); }\n",
      "init_shapes.stan");
  char err[8192]{};
  stanli_model* model = c.ok
                            ? stanli_model_new_with_opts(
                                  c.mir.c_str(), "{}", nullptr, err, sizeof err)
                            : nullptr;
  if (model == nullptr) {
    ++failures;
    std::printf("FAIL init shape model: %s %s\n", c.error.c_str(), err);
    return;
  }
  const std::map<std::string, std::string> base = {
      {"s", "0.5"},
      {"P", "[[1, 2, 3], [4, 5, 6]]"},
      {"av", "[[1, 2, 3], [4, 5, 6]]"},
      {"tp", R"({"1": 0.1, "2": [0.2, 0.3]})"},
      {"atp", R"([{"1": 0.1, "2": [0.2, 0.3]}, {"1": 0.4, "2": [0.5, 0.6]}])"}};
  const std::string stage = "processing stage=parameter initialization; ";
  const std::string ndims =
      "mismatch in number dimensions declared and found in context; " + stage;
  const std::string dim =
      "mismatch in dimension declared and found in context; " + stage;
  struct Case {
    const char* name;
    std::map<std::string, std::string> change;
    std::string want;  // empty: accepted
  };
  const std::vector<Case> cases = {
      {"ok", {}, ""},
      {"an int for a real", {{"s", "1"}, {"P", "[[1, 2, 3], [4, 5, 6]]"}}, ""},
      {"a flat matrix",
       {{"P", "[1, 2, 3, 4, 5, 6]"}},
       ndims + "variable name=P; dims declared=(2,3); dims found=(6)"},
      {"a transposed matrix",
       {{"P", "[[1, 2], [3, 4], [5, 6]]"}},
       dim + "variable name=P; position=0; dims declared=(2,3); dims "
             "found=(3,2)"},
      {"a short matrix",
       {{"P", "[[1, 2, 3]]"}},
       dim + "variable name=P; position=0; dims declared=(2,3); dims "
             "found=(1,3)"},
      {"a scalar as a list", {{"s", "[0.5]"}}, ""},
      {"a flat array of vectors",
       {{"av", "[1, 2, 3, 4, 5, 6]"}},
       ndims + "variable name=av; dims declared=(2,3); dims found=(6)"},
      {"a transposed array of vectors",
       {{"av", "[[1, 2], [3, 4], [5, 6]]"}},
       dim + "variable name=av; position=0; dims declared=(2,3); dims "
             "found=(3,2)"},
      {"a scalar tuple slot for a vector",
       {{"tp", R"({"1": 0.1, "2": 0.2})"}},
       ndims + "variable name=tp.2; dims declared=(2); dims found=()"},
      {"a list tuple slot for a scalar",
       {{"tp", R"({"1": [0.1], "2": [0.2, 0.3]})"}},
       ""},
      {"a short slot in an array of tuples",
       {{"atp", R"([{"1": 0.1, "2": [0.2]}, {"1": 0.4, "2": [0.5]}])"}},
       dim + "variable name=atp.2; position=1; dims declared=(2,2); dims "
             "found=(2,1)"},
      {"an empty vector[0]", {{"z", "[]"}}, ""},
      {"a scalar for vector[0]", {{"z", "1.0"}}, ""},
      {"an empty matrix[0, 3]", {{"Z", "[]"}}, ""},
      {"rows for matrix[0, 3]", {{"Z", "[[], [], []]"}}, ""},
      {"an empty array[0] vector[3]", {{"a0", "[]"}}, ""},
      {"an empty array[2] vector[0]", {{"a20", "[]"}}, ""},
      {"every zero-size parameter empty",
       {{"z", "[]"}, {"Z", "[]"}, {"a0", "[]"}, {"a20", "[]"}},
       ""},
      {"array[2] vector[0] nested", {{"a20", "[[], []]"}}, ""},
  };
  std::vector<double> q((size_t)stanli_n_unconstrained(model));
  for (const Case& k : cases) {
    std::map<std::string, std::string> doc = base;
    for (const auto& [name, value] : k.change) doc[name] = value;
    std::string json = "{";
    for (const auto& [name, value] : doc)
      json += (json.size() > 1 ? ", \"" : "\"") + name + "\": " + value;
    json += "}";
    err[0] = '\0';
    const bool accepted = abi9_unconstrain_inits(model, json.c_str(), q.data(),
                                                 err, sizeof err) == 0;
    if (k.want.empty()
            ? !accepted
            : accepted || std::string(err).find(k.want) == std::string::npos) {
      ++failures;
      std::printf("FAIL init shape, %s: %s\n  got: %s\n  want: %s\n", k.name,
                  accepted ? "accepted" : "refused", err,
                  k.want.empty() ? "accepted" : k.want.c_str());
    }
  }
  stanli_model_free(model);
}

void expect_unconstrain_inits_partial() {
  char err[8192]{};

  // 1. Model whose transformed parameters ALWAYS reject and whose generated
  // quantities advance wa_rng. Partial unconstrain must NOT execute either
  // block and must NOT advance wa_rng.
  {
    const char* code =
        "parameters { real a; real<lower=0> b; real<lower=a> c; }\n"
        "transformed parameters {\n"
        "  real bad = a;\n"
        "  reject(\"transformed parameters must not run during partial "
        "init\");\n"
        "}\n"
        "model { a ~ std_normal(); b ~ exponential(1); c ~ normal(a, 1); }\n"
        "generated quantities { real g = normal_rng(0, 1); }\n";
    stanli_model* m = from_stan(code);
    if (m != nullptr) {
      const size_t n = (size_t)stanli_n_unconstrained(m);
      const std::vector<double> fb = {1.25, -0.5, 0.3};
      std::vector<double> out(n, 0.0);
      abi9_wa_seed_chain(m, 42, 1);
      const double c_val = 1.25 + std::exp(0.4);
      char json_buf[128];
      std::snprintf(json_buf, sizeof json_buf, "{\"c\": %.17g}", c_val);
      const std::string json = json_buf;
      if (abi9_unconstrain_inits_partial(m, json.c_str(), fb.data(), fb.size(),
                                         out.data(), out.size(), err,
                                         sizeof err) != 0) {
        ++failures;
        std::printf("FAIL partial unconstrain with rejecting tp: %s\n", err);
      } else {
        if (out[0] != fb[0] || out[1] != fb[1] ||
            !(std::abs(out[2] - 0.4) <= 1e-9)) {
          ++failures;
          std::printf(
              "FAIL partial unconstrain values: got [%.17g, %.17g, %.17g]\n",
              out[0], out[1], out[2]);
        }
      }

      if (abi9_unconstrain_inits_partial(m, "{}", fb.data(), n - 1, out.data(),
                                         n, err, sizeof err) == 0) {
        ++failures;
        std::printf("FAIL partial unconstrain accepted short fallback_len\n");
      }
      if (abi9_unconstrain_inits_partial(m, "{}", fb.data(), n, out.data(),
                                         n - 1, err, sizeof err) == 0) {
        ++failures;
        std::printf("FAIL partial unconstrain accepted short out_len\n");
      }
      if (abi9_unconstrain_inits_partial(m, R"({"b": -1.0})", fb.data(), n,
                                         out.data(), n, err, sizeof err) == 0) {
        ++failures;
        std::printf("FAIL partial unconstrain accepted invalid b=-1\n");
      }
      if (abi9_unconstrain_inits_partial(m, R"({"c": 0.5})", fb.data(), n,
                                         out.data(), n, err, sizeof err) == 0) {
        ++failures;
        std::printf("FAIL partial unconstrain accepted c < omitted a\n");
      }
      stanli_model_free(m);
    }
  }

  // 2. Verify wa_rng is untouched by stanli_unconstrain_inits_partial.
  {
    const char* code =
        "parameters { real a; real<lower=0> b; }\n"
        "model { a ~ std_normal(); b ~ exponential(1); }\n"
        "generated quantities { real g = normal_rng(0, 1); }\n";
    stanli_model* m1 = from_stan(code);
    stanli_model* m2 = from_stan(code);
    if (m1 != nullptr && m2 != nullptr) {
      abi9_wa_seed_chain(m1, 777, 1);
      abi9_wa_seed_chain(m2, 777, 1);
      const std::vector<double> fb = {0.2, -0.3};
      std::vector<double> out(2, 0.0);
      if (abi9_unconstrain_inits_partial(m1, R"({"a": 1.5})", fb.data(), 2,
                                         out.data(), 2, err, sizeof err) != 0) {
        ++failures;
        std::printf("FAIL wa_rng test partial unconstrain: %s\n", err);
      }
      const int64_t ncols = stanli_wa_n_columns(m1);
      std::vector<double> r1((size_t)ncols), r2((size_t)ncols);
      const int rc1 = stanli_wa_row(m1, out.data(), r1.data());
      const int rc2 = stanli_wa_row(m2, out.data(), r2.data());
      if (rc1 != 0 || rc2 != 0) {
        ++failures;
        std::printf("FAIL wa_rng test stanli_wa_row returned rc1=%d rc2=%d\n",
                    rc1, rc2);
      } else if (r1 != r2) {
        ++failures;
        std::printf("FAIL stanli_unconstrain_inits_partial mutated wa_rng\n");
      }
    }
    if (m1) stanli_model_free(m1);
    if (m2) stanli_model_free(m2);
  }

  // 3. Tuples and arrays of tuples with a downstream parameter-dependent bound
  // referencing an omitted tuple element.
  {
    const char* code =
        "parameters {\n"
        "  tuple(real, real<lower=0>) t;\n"
        "  array[2] tuple(real, vector<lower=0>[2]) at;\n"
        "  real<lower=at[2].1> after_at;\n"
        "  simplex[3] s;\n"
        "  cholesky_factor_corr[3] L;\n"
        "  ordered[3] o;\n"
        "  sum_to_zero_vector[3] z;\n"
        "}\n"
        "model {\n"
        "  t.1 ~ std_normal(); t.2 ~ exponential(1);\n"
        "  for (i in 1:2) { at[i].1 ~ std_normal(); at[i].2 ~ exponential(1); "
        "}\n"
        "  after_at ~ normal(at[2].1, 1);\n"
        "  s ~ dirichlet(rep_vector(1, 3));\n"
        "  L ~ lkj_corr_cholesky(2);\n"
        "  o ~ std_normal();\n"
        "  z ~ std_normal();\n"
        "}\n";
    stanli_model* m = from_stan(code);
    if (m != nullptr) {
      const size_t n = (size_t)stanli_n_unconstrained(m);
      std::vector<double> fb(n);
      for (size_t i = 0; i < n; ++i) fb[i] = 0.1 * (double)(i + 1) - 0.5;
      const double at2_1 = fb[5];
      const double after_at_val = at2_1 + std::exp(0.6);
      char json_buf[256];
      std::snprintf(json_buf, sizeof json_buf,
                    "{\"after_at\": %.17g, \"s\": [0.2, 0.3, 0.5]}",
                    after_at_val);
      const std::string json = json_buf;
      std::vector<double> out(n, 0.0);
      if (abi9_unconstrain_inits_partial(m, json.c_str(), fb.data(), n,
                                         out.data(), n, err, sizeof err) != 0) {
        ++failures;
        std::printf("FAIL tuple/structured partial unconstrain: %s\n", err);
      } else {
        for (size_t i = 0; i < 8; ++i) {
          if (out[i] != fb[i]) {
            ++failures;
            std::printf("FAIL tuple omitted coord %zu mismatch\n", i);
          }
        }
        if (!(std::abs(out[8] - 0.6) <= 1e-9)) {
          ++failures;
          std::printf("FAIL after_at got %.17g want 0.6\n", out[8]);
        }
        for (size_t i = 11; i < n; ++i) {
          if (out[i] != fb[i]) {
            ++failures;
            std::printf("FAIL structured omitted coord %zu mismatch\n", i);
          }
        }
      }
      stanli_model_free(m);
    }
  }

  // 4. LowerUpper cancellation boundary: omitted a in [-1, 1] with x = 1e-17
  // reconstructs a = tanh(0.5e-17) = 5e-18 (matching write_array), so
  // b = 2.5e-18 is rejected and b = 5e-18 + 1e-17 is accepted.
  {
    const char* code =
        "parameters { real<lower=-1, upper=1> a; real<lower=a> b; }\n"
        "model { a ~ std_normal(); b ~ normal(a, 1); }\n";
    stanli_model* m = from_stan(code);
    if (m != nullptr) {
      const std::vector<double> fb = {1e-17, 0.0};
      std::vector<double> out(2, 0.0);
      if (abi9_unconstrain_inits_partial(m, R"({"b": 2.5e-18})", fb.data(), 2,
                                         out.data(), 2, err, sizeof err) == 0) {
        ++failures;
        std::printf(
            "FAIL LowerUpper cancellation: accepted b=2.5e-18 below a=5e-18\n");
      }
      if (abi9_unconstrain_inits_partial(m, R"({"b": 1.5e-17})", fb.data(), 2,
                                         out.data(), 2, err, sizeof err) != 0) {
        ++failures;
        std::printf("FAIL LowerUpper cancellation: rejected valid b: %s\n",
                    err);
      } else if (!(std::abs(out[1] - std::log(1e-17)) <= 1e-9)) {
        ++failures;
        std::printf("FAIL LowerUpper cancellation: got %.17g want %.17g\n",
                    out[1], std::log(1e-17));
      }
      stanli_model_free(m);
    }
  }

  // 5. Unused omitted unit_vector with (0, 0) fallback must not throw.
  {
    const char* code =
        "parameters { real x; unit_vector[2] u; }\n"
        "model { x ~ std_normal(); u ~ std_normal(); }\n";
    stanli_model* m = from_stan(code);
    if (m != nullptr) {
      const std::vector<double> fb = {0.0, 0.0, 0.0};
      std::vector<double> out(3, -1.0);
      if (abi9_unconstrain_inits_partial(m, R"({"x": 1.5})", fb.data(), 3,
                                         out.data(), 3, err, sizeof err) != 0) {
        ++failures;
        std::printf("FAIL unused unit_vector(0,0) threw: %s\n", err);
      } else if (out[0] != 1.5 || out[1] != 0.0 || out[2] != 0.0) {
        ++failures;
        std::printf("FAIL unused unit_vector(0,0) values mismatch\n");
      }
      stanli_model_free(m);
    }
  }

  // 5b. Runtime-guarded bound referencing unit_vector[2] u when branch is
  // untaken (use_u = 0): lazy constraining must NOT constrain u on (0, 0).
  {
    const char* code =
        "data { int use_u; }\n"
        "parameters { unit_vector[2] u; real<lower=(use_u ? u[1] : 0)> x; }\n"
        "model { u ~ std_normal(); x ~ exponential(1); }\n";
    stanli_model* m = from_stan(code, R"({"use_u": 0})");
    if (m != nullptr) {
      const std::vector<double> fb = {0.0, 0.0, 0.0};
      std::vector<double> out(3, -1.0);
      if (abi9_unconstrain_inits_partial(m, R"({"x": 1.0})", fb.data(), 3,
                                         out.data(), 3, err, sizeof err) != 0) {
        ++failures;
        std::printf("FAIL runtime-guarded unit_vector(0,0) threw: %s\n", err);
      } else if (out[0] != 0.0 || out[1] != 0.0 ||
                 !(std::abs(out[2] - 0.0) <= 1e-12)) {
        ++failures;
        std::printf("FAIL runtime-guarded unit_vector(0,0) values mismatch\n");
      }
      stanli_model_free(m);
    }
  }

  // 5c. UDF parameter named `u` shadowing omitted unit_vector[2] u (0,0) must
  // NOT trigger lazy constraining of model parameter u.
  {
    const char* code =
        "functions { real lower_bound(real u) { return u; } }\n"
        "parameters { unit_vector[2] u; real<lower=lower_bound(0.5)> x; }\n"
        "model { u ~ std_normal(); x ~ normal(1, 1); }\n";
    stanli_model* m = from_stan(code);
    if (m != nullptr) {
      const std::vector<double> fb = {0.0, 0.0, 0.0};
      std::vector<double> out(3, -1.0);
      if (abi9_unconstrain_inits_partial(m, R"({"x": 1.5})", fb.data(), 3,
                                         out.data(), 3, err, sizeof err) != 0) {
        ++failures;
        std::printf("FAIL UDF param shadowing omitted u threw: %s\n", err);
      } else if (out[0] != 0.0 || out[1] != 0.0 ||
                 !(std::abs(out[2] - 0.0) <= 1e-12)) {
        ++failures;
        std::printf("FAIL UDF param shadowing omitted u values mismatch\n");
      }
      stanli_model_free(m);
    }
  }

  // 5d. Omitted zero-size parameter whose bound references omitted
  // unit_vector[2] u (0,0), even when read by a later parameter via sum(z),
  // must materialize an empty vector without evaluating its unused bound.
  {
    const char* code =
        "parameters {\n"
        "  unit_vector[2] u;\n"
        "  vector<lower=u[1]>[0] z;\n"
        "  real<lower=sum(z)> x;\n"
        "}\n"
        "model { u ~ std_normal(); x ~ exponential(1); }\n";
    stanli_model* m = from_stan(code);
    if (m != nullptr) {
      const std::vector<double> fb = {0.0, 0.0, 0.0};
      std::vector<double> out(3, -1.0);
      if (abi9_unconstrain_inits_partial(m, R"({"x": 1.0})", fb.data(), 3,
                                         out.data(), 3, err, sizeof err) != 0) {
        ++failures;
        std::printf("FAIL zero-size omitted param sum(z) threw: %s\n", err);
      } else if (out[0] != 0.0 || out[1] != 0.0 ||
                 !(std::abs(out[2] - 0.0) <= 1e-12)) {
        ++failures;
        std::printf("FAIL zero-size omitted param sum(z) values mismatch\n");
      }
      stanli_model_free(m);
    }
  }

  // 5e. Conditional tuple-returning bound executes in exact program order.
  {
    const char* code =
        "functions {\n"
        "  tuple(real, real) pair_bound(real a) { return (a, a + 1); }\n"
        "}\n"
        "data { int flag; }\n"
        "parameters {\n"
        "  unit_vector[2] u;\n"
        "  real<lower=((flag == 1 && pair_bound(u[1]).1 > 0) ? 2 : 1)> x;\n"
        "}\n"
        "model { u ~ std_normal(); x ~ normal(3, 1); }\n";
    stanli_model* m0 = from_stan(code, R"({"flag": 0})");
    if (m0 != nullptr) {
      // flag == 0: short-circuit false => lower bound is 1, u=(0,0) untouched.
      const std::vector<double> fb0 = {0.0, 0.0, 0.0};
      std::vector<double> out(3, -1.0);
      if (abi9_unconstrain_inits_partial(m0, R"({"x": 2.0})", fb0.data(), 3,
                                         out.data(), 3, err, sizeof err) != 0) {
        ++failures;
        std::printf("FAIL conditional tuple bound (flag=0) threw: %s\n", err);
      } else if (out[0] != 0.0 || out[1] != 0.0 ||
                 !(std::abs(out[2] - 0.0) <= 1e-12)) {
        ++failures;
        std::printf("FAIL conditional tuple bound (flag=0) got %.17g want 0\n",
                    out[2]);
      }
      stanli_model_free(m0);
    }
    stanli_model* m1 = from_stan(code, R"({"flag": 1})");
    if (m1 != nullptr) {
      // flag == 1: pair_bound(0.6).1 = 0.6 > 0 => lower bound is 2.
      const std::vector<double> fb1 = {0.6, 0.8, 0.0};
      std::vector<double> out(3, -1.0);
      if (abi9_unconstrain_inits_partial(m1, R"({"x": 3.0})", fb1.data(), 3,
                                         out.data(), 3, err, sizeof err) != 0) {
        ++failures;
        std::printf("FAIL conditional tuple bound (flag=1) threw: %s\n", err);
      } else if (out[0] != 0.6 || out[1] != 0.8 ||
                 !(std::abs(out[2] - 0.0) <= 1e-12)) {
        ++failures;
        std::printf("FAIL conditional tuple bound (flag=1) got %.17g want 0\n",
                    out[2]);
      }
      // Whitened {} must still run the transform_inits prelude and reject on
      // singular u=(0,0) when flag == 1, identically to unwhitened {}.
      const double zero_q[3] = {0.0, 0.0, 0.0};
      const int64_t perm3[3] = {0, 1, 2};
      const int64_t cp3[4] = {0, 1, 2, 3};
      const int64_t ri3[3] = {0, 1, 2};
      const double v3[3] = {1.0, 1.0, 1.0};
      stanli_model* wm1 = abi9_model_whiten(m1, zero_q, 3, perm3, cp3, ri3, v3,
                                            3, err, sizeof err);
      if (wm1 == nullptr) {
        ++failures;
        std::printf("FAIL abi9_model_whiten(m1): %s\n", err);
      } else {
        const std::vector<double> fb_zero = {0.0, 0.0, 0.0};
        if (abi9_unconstrain_inits_partial(wm1, "{}", fb_zero.data(), 3,
                                           out.data(), 3, err,
                                           sizeof err) == 0) {
          ++failures;
          std::printf(
              "FAIL whitened {} bypassed transform_inits prelude rejection\n");
        }
        stanli_model_free(wm1);
      }
      stanli_model_free(m1);
    }
  }

  // 5f. Chained omitted parameter dependencies (a -> b -> c) plus
  // runtime-guarded branch over a supplied parameter so omitted u=(0,0) is
  // constrained only when the runtime branch is taken.
  {
    const char* code =
        "parameters {\n"
        "  real<lower=0> a;\n"
        "  real<lower=a> b;\n"
        "  real<lower=b> c;\n"
        "  unit_vector[2] u;\n"
        "  real<lower=(c > 10 ? u[1] : 0)> d;\n"
        "}\n"
        "model {\n"
        "  a ~ exponential(1); b ~ normal(a, 1); c ~ normal(b, 1);\n"
        "  u ~ std_normal(); d ~ exponential(1);\n"
        "}\n";
    stanli_model* m = from_stan(code);
    if (m != nullptr) {
      // a = exp(0.5), b = a + exp(0.25), c supplied = b + exp(0.75) < 10.
      const double a_val = std::exp(0.5);
      const double b_val = a_val + std::exp(0.25);
      const double c_val = b_val + std::exp(0.75);
      const std::vector<double> fb = {0.5, 0.25, 0.0, 0.0, 0.0, 0.0};
      char json_buf[256];
      std::snprintf(json_buf, sizeof json_buf, "{\"c\": %.17g, \"d\": 2.0}",
                    c_val);
      std::vector<double> out(6, -99.0);
      if (abi9_unconstrain_inits_partial(m, json_buf, fb.data(), 6, out.data(),
                                         6, err, sizeof err) != 0) {
        ++failures;
        std::printf("FAIL chained omitted deps (untaken branch) threw: %s\n",
                    err);
      } else if (out[0] != 0.5 || out[1] != 0.25 ||
                 !(std::abs(out[2] - 0.75) <= 1e-9) || out[3] != 0.0 ||
                 out[4] != 0.0 || !(std::abs(out[5] - std::log(2.0)) <= 1e-9)) {
        ++failures;
        std::printf("FAIL chained omitted deps values mismatch\n");
      }
      // Now supply c = 20.0 > 10 so the runtime branch IS taken and u=(0,0)
      // must reject, while u=(0.6,0.8) succeeds with lower bound 0.6.
      if (abi9_unconstrain_inits_partial(m, R"({"c": 20.0, "d": 2.0})",
                                         fb.data(), 6, out.data(), 6, err,
                                         sizeof err) == 0) {
        ++failures;
        std::printf("FAIL runtime branch accepted singular u=(0,0)\n");
      }
      const std::vector<double> fb_ok = {0.5, 0.25, 0.0, 0.6, 0.8, 0.0};
      if (abi9_unconstrain_inits_partial(m, R"({"c": 20.0, "d": 2.0})",
                                         fb_ok.data(), 6, out.data(), 6, err,
                                         sizeof err) != 0) {
        ++failures;
        std::printf("FAIL runtime branch valid u threw: %s\n", err);
      } else if (!(std::abs(out[5] - std::log(2.0 - 0.6)) <= 1e-9)) {
        ++failures;
        std::printf("FAIL runtime branch d got %.17g want %.17g\n", out[5],
                    std::log(2.0 - 0.6));
      }
      stanli_model_free(m);
    }
  }

  // 6. Coupled whitened model: empty {} preserves fallback_q in whitened
  // coordinates, and partial init merges in base unconstrained coordinates.
  {
    const char* code =
        "parameters { real a; real b; }\n"
        "model { a ~ std_normal(); b ~ std_normal(); }\n";
    stanli_model* base = from_stan(code);
    if (base != nullptr) {
      // Coupled lower-triangular L = [[2, 0], [1, 3]], q_hat = [0.5, -0.5].
      const double q_hat[2] = {0.5, -0.5};
      const int64_t perm[2] = {0, 1};
      const int64_t col_ptr[3] = {0, 2, 3};
      const int64_t row_idx[3] = {0, 1, 1};
      const double vals[3] = {2.0, 1.0, 3.0};
      stanli_model* wm = abi9_model_whiten(base, q_hat, 2, perm, col_ptr,
                                           row_idx, vals, 3, err, sizeof err);
      if (wm == nullptr) {
        ++failures;
        std::printf("FAIL stanli_model_whiten: %s\n", err);
      } else {
        const std::vector<double> z_fb = {0.4, -0.7};
        std::vector<double> z_out(2, 0.0);
        if (abi9_unconstrain_inits_partial(wm, "{}", z_fb.data(), 2,
                                           z_out.data(), 2, err,
                                           sizeof err) != 0) {
          ++failures;
          std::printf("FAIL whitened empty partial init: %s\n", err);
        } else if (!(std::abs(z_out[0] - z_fb[0]) <= 1e-12) ||
                   !(std::abs(z_out[1] - z_fb[1]) <= 1e-12)) {
          ++failures;
          std::printf("FAIL whitened empty partial init did not preserve z\n");
        }
        if (abi9_unconstrain_inits_partial(wm, R"({"a": 2.5})", z_fb.data(), 2,
                                           z_out.data(), 2, err,
                                           sizeof err) != 0) {
          ++failures;
          std::printf("FAIL whitened partial init: %s\n", err);
          // stanli_model_whiten uses precision factor L: z = L^T (q - q_hat).
          // At z_fb = [0.4, -0.7], dq1 = -7/30. Supplying a = 2.5 sets dq0
          // = 2.0, so z_out = [2*2.0 + 1*(-7/30), 3*(-7/30)] = [113/30, -0.7].
        } else if (!(std::abs(z_out[0] - (113.0 / 30.0)) <= 1e-12) ||
                   !(std::abs(z_out[1] - (-0.7)) <= 1e-12)) {
          ++failures;
          std::printf("FAIL whitened partial init got [%.17g, %.17g]\n",
                      z_out[0], z_out[1]);
        }
        stanli_model_free(wm);
      }
      // Large q_hat = 2^54: empty {} init must copy fallback_q directly without
      // a lossy to_q/to_z round-trip (which would round z = 1.0 to 0.0).
      const double big_q_hat[2] = {18014398509481984.0, 0.0};
      const int64_t id_col_ptr[3] = {0, 1, 2};
      const int64_t id_row_idx[2] = {0, 1};
      const double id_vals[2] = {1.0, 1.0};
      stanli_model* wm_big =
          abi9_model_whiten(base, big_q_hat, 2, perm, id_col_ptr, id_row_idx,
                            id_vals, 2, err, sizeof err);
      if (wm_big == nullptr) {
        ++failures;
        std::printf("FAIL abi9_model_whiten(big q_hat): %s\n", err);
      } else {
        const std::vector<double> z_fb = {1.0, -0.5};
        std::vector<double> z_out(2, 0.0);
        if (abi9_unconstrain_inits_partial(wm_big, "{}", z_fb.data(), 2,
                                           z_out.data(), 2, err,
                                           sizeof err) != 0) {
          ++failures;
          std::printf("FAIL whitened big q_hat empty init: %s\n", err);
        } else if (z_out[0] != 1.0 || z_out[1] != -0.5) {
          ++failures;
          std::printf(
              "FAIL whitened big q_hat empty init lost precision: [%.17g, "
              "%.17g]\n",
              z_out[0], z_out[1]);
        }
        stanli_model_free(wm_big);
      }
      stanli_model_free(base);
    }
  }

  // 7. Nested tuple partial-leaf JSON and omitted structured leaves
  // (sum_to_zero_matrix, stochastic matrices, zero-free-coord simplex[1] /
  // cholesky_factor_corr[1]) verified against write_array via downstream
  // bounds.
  {
    const char* code =
        "parameters {\n"
        "  tuple(real, tuple(real, real<lower=0>)) nt;\n"
        "  sum_to_zero_matrix[3, 3] szm;\n"
        "  column_stochastic_matrix[3, 2] csm;\n"
        "  row_stochastic_matrix[2, 3] rsm;\n"
        "  simplex[1] s1;\n"
        "  cholesky_factor_corr[1] L1;\n"
        "  real<lower=szm[2, 3]> d_szm;\n"
        "  real<lower=csm[3, 2]> d_csm;\n"
        "  real<lower=rsm[2, 3]> d_rsm;\n"
        "  real<lower=s1[1]> d_s1;\n"
        "  real<lower=L1[1, 1]> d_L1;\n"
        "}\n"
        "model {\n"
        "  nt.1 ~ std_normal(); nt.2.1 ~ std_normal(); nt.2.2 ~ "
        "exponential(1);\n"
        "  to_vector(szm) ~ std_normal();\n"
        "  to_vector(csm) ~ std_normal();\n"
        "  to_vector(rsm) ~ std_normal();\n"
        "  d_szm ~ normal(szm[2, 3], 1);\n"
        "  d_csm ~ normal(csm[3, 2], 1);\n"
        "  d_rsm ~ normal(rsm[2, 3], 1);\n"
        "  d_s1 ~ normal(s1[1], 1);\n"
        "  d_L1 ~ normal(L1[1, 1], 1);\n"
        "}\n";
    stanli_model* m = from_stan(code);
    if (m != nullptr) {
      const size_t n = (size_t)stanli_n_unconstrained(m);
      std::vector<double> fb(n);
      for (size_t i = 0; i < n; ++i) fb[i] = 0.13 * (double)(i + 1) - 0.8;
      // Get exact constrained values from write_array at fb.
      const int64_t ncols = stanli_wa_n_columns(m);
      std::vector<double> wa((size_t)ncols, 0.0);
      if (stanli_wa_row(m, fb.data(), wa.data()) != 0) {
        ++failures;
        std::printf("FAIL structured partial test stanli_wa_row failed\n");
      } else {
        auto find_col = [&](const std::string& target) -> double {
          for (int64_t c = 0; c < ncols; ++c)
            if (stanli_wa_column_name(m, c) == target) return wa[(size_t)c];
          ++failures;
          std::printf("FAIL column not found: %s\n", target.c_str());
          return 0.0;
        };
        const double szm_23 = find_col("szm.2.3");
        const double csm_32 = find_col("csm.3.2");
        const double rsm_23 = find_col("rsm.2.3");
        const double s1_1 = find_col("s1.1");
        const double L1_11 = find_col("L1.1.1");
        char jbuf[512];
        std::snprintf(jbuf, sizeof jbuf,
                      "{\"nt\": {\"2\": {\"1\": 0.75}}, "
                      "\"d_szm\": %.17g, \"d_csm\": %.17g, \"d_rsm\": %.17g, "
                      "\"d_s1\": %.17g, \"d_L1\": %.17g}",
                      szm_23 + std::exp(0.1), csm_32 + std::exp(0.2),
                      rsm_23 + std::exp(0.3), s1_1 + std::exp(0.4),
                      L1_11 + std::exp(0.5));
        std::vector<double> out(n, 0.0);
        if (abi9_unconstrain_inits_partial(m, jbuf, fb.data(), n, out.data(), n,
                                           err, sizeof err) != 0) {
          ++failures;
          std::printf("FAIL structured/nested-tuple partial init: %s\n", err);
        } else {
          // nt.1 (0) omitted, nt.2.1 (1) supplied = 0.75, nt.2.2 (2) omitted.
          if (out[0] != fb[0] || out[1] != 0.75 || out[2] != fb[2]) {
            ++failures;
            std::printf("FAIL nested tuple partial leaf values mismatch\n");
          }
          // Last 5 unconstrained coords are d_szm..d_L1 -> 0.1..0.5.
          for (size_t k = 0; k < 5; ++k) {
            const double want = 0.1 * (double)(k + 1);
            if (!(std::abs(out[n - 5 + k] - want) <= 1e-9)) {
              ++failures;
              std::printf("FAIL structured bound %zu got %.17g want %.17g\n", k,
                          out[n - 5 + k], want);
            }
          }
        }
      }
      stanli_model_free(m);
    }
  }
}

// R writes a length-1 starting value as a scalar, so a scalar is accepted for
// a parameter whose extents are all 1 and lands in its one element.
void expect_scalar_init_for_length_one() {
  stanli_model* model = from_stan(
      "parameters { vector[1] v; array[1] real<lower=0> w; matrix[1, 1] m; }\n"
      "model { v ~ normal(0, 1); w ~ exponential(1); to_vector(m) ~ "
      "normal(0, 1); }\n");
  if (model == nullptr) return;
  std::vector<double> q(3);
  char err[8192]{};
  const bool accepted =
      abi9_unconstrain_inits(model, R"({"v": 0.7, "w": 2.0, "m": -1.5})",
                             q.data(), err, sizeof err) == 0;
  expect_true(std::string("scalar inits for length-1 parameters: ") + err,
              accepted);
  if (accepted) {
    expect_near("scalar init for vector[1]", q[0], 0.7);
    expect_near("scalar init for array[1] real<lower=0>", q[1], std::log(2.0));
    expect_near("scalar init for matrix[1, 1]", q[2], -1.5);
  }
  stanli_model_free(model);
}

// A starting value whose dims differ from the declared ones only by extents
// of 1 is accepted, and each value lands in its own element. Every parameter
// here is unconstrained, so the free vector holds the values themselves.
void expect_unit_extent_inits() {
  stanli_model* model = from_stan(
      "parameters { vector[1] v; row_vector[1] rv; array[1] real a1;"
      "  array[1] vector[1] av; array[3] vector[1] a3; vector[3] c;"
      "  array[3] real r3; matrix[1, 1] m; real s;"
      "  array[2] tuple(vector[1], real) t;"
      "  array[1, 2] tuple(real, vector[3]) z; }\n"
      "model { s ~ normal(0, 1); }\n");
  if (model == nullptr) return;
  std::vector<double> q((size_t)stanli_n_unconstrained(model));
  char err[8192]{};
  const char* json =
      R"({"v": [[1]], "rv": [[2]], "a1": [[3]], "av": [4], "a3": [5, 6, 7],)"
      R"( "c": [[8], [9], [10]], "r3": [[11, 12, 13]], "m": [14], "s": [15],)"
      R"( "t": [{"1": 16, "2": 17}, {"1": 18, "2": 19}],)"
      R"( "z": [{"1": 20, "2": [21, 22, 23]}, {"1": 24, "2": [25, 26, 27]}]})";
  const bool accepted =
      abi9_unconstrain_inits(model, json, q.data(), err, sizeof err) == 0;
  expect_true(std::string("inits that differ by extents of 1: ") + err,
              accepted);
  // The free vector takes an array of tuples element by element, so the
  // values are 1, 2, ..., 27 in order.
  std::vector<double> want(27);
  for (size_t k = 0; k < want.size(); ++k) want[k] = (double)(k + 1);
  expect_true("unit-extent inits fill every coordinate",
              q.size() == want.size());
  if (accepted && q.size() == want.size())
    for (size_t k = 0; k < want.size(); ++k)
      expect_near("unit-extent init coordinate " + std::to_string(k), q[k],
                  want[k]);
  for (const char* bad :
       {R"({"v": [1], "rv": [2], "a1": [3], "av": [4], "a3": [5, 6, 7],)"
        R"( "c": [8, 9, 10], "r3": [11, 12, 13], "m": [14], "s": 15,)"
        R"( "t": [{"1": 16, "2": 17}, {"1": 18, "2": 19}],)"
        R"( "z": [[{"1": 20, "2": [21, 22]}, {"1": 24, "2": [25, 26]}]]})"}) {
    err[0] = '\0';
    expect_true(
        "a short tuple part is still refused",
        abi9_unconstrain_inits(model, bad, q.data(), err, sizeof err) != 0);
  }
  stanli_model_free(model);
  stanli_model* corr = from_stan(
      "parameters { cholesky_factor_corr[2] L; array[2, 3, 1] real p; }\n"
      "model { }\n");
  if (corr == nullptr) return;
  std::vector<double> qc((size_t)stanli_n_unconstrained(corr));
  struct Bad {
    const char* json;
    const char* want;
  };
  for (
      const Bad& b :
      {Bad{R"({"L": [1, 0.6, 0, 0.8], "p": [[[1], [2], [3]], [[4], [5], [6]]]})",
           "variable name=L; dims declared=(2,2); dims found=(4)"},
       Bad{R"({"L": [[1, 0], [0.6, 0.8]], "p": [[[1], [2]], [[3], [4]], [[5], [6]]]})",
           "variable name=p; position=0; dims declared=(2,3,1); dims "
           "found=(3,2,1)"}}) {
    err[0] = '\0';
    const bool refused =
        abi9_unconstrain_inits(corr, b.json, qc.data(), err, sizeof err) != 0;
    expect_true(std::string("refuse ") + b.want + "; got: " + err,
                refused && std::string(err).find(b.want) != std::string::npos);
  }
  stanli_model_free(corr);
}

// The parameters block's declarations, read the same way, leave out
// transformed parameters and generated quantities.
void expect_parameter_declarations() {
  if (!stanli_has_embedded_stanc()) return;
  const Compilation c = compile(
      "data { int N; }\n"
      "parameters { real mu; vector[N] v; tuple(real, vector[2]) tp;"
      "  array[2, 2] tuple(real, real) w; cholesky_factor_corr[3] L; }\n"
      "transformed parameters { real t = mu; }\n"
      "model { mu ~ normal(0, 1); }\n"
      "generated quantities { real g = mu; }\n",
      "parameter_declarations.stan");
  char err[1024]{};
  stanli_data_declarations* d =
      c.ok ? stanli_parameter_declarations_new(c.mir.c_str(), err, sizeof err)
           : nullptr;
  if (d == nullptr) {
    ++failures;
    std::printf("FAIL parameter declarations: %s %s\n", c.error.c_str(), err);
    return;
  }
  const std::vector<std::string> names = {"mu", "v", "tp", "w", "L"};
  expect_true("parameter declaration count",
              stanli_data_declarations_n(d) == (int64_t)names.size());
  for (size_t i = 0; i < names.size(); ++i) {
    const char* name = stanli_data_declaration_name(d, (int64_t)i);
    expect_true("parameter declaration name " + names[i],
                name != nullptr && names[i] == name);
  }
  const int64_t v = stanli_data_declaration_type(d, 1);
  expect_true("v is a vector whose size comes from data",
              stanli_type_kind_of(d, v) == STANLI_TYPE_VECTOR &&
                  stanli_type_dim(d, v, 0) == -1);
  const int64_t tp = stanli_data_declaration_type(d, 2);
  expect_true("tp is a tuple of two parts",
              stanli_type_kind_of(d, tp) == STANLI_TYPE_TUPLE &&
                  stanli_type_n_parts(d, tp) == 2 &&
                  stanli_type_kind_of(d, stanli_type_part(d, tp, 1)) ==
                      STANLI_TYPE_VECTOR);
  const int64_t w = stanli_data_declaration_type(d, 3);
  expect_true("w is an array[2, 2] of tuples",
              stanli_type_kind_of(d, w) == STANLI_TYPE_TUPLE &&
                  stanli_type_n_array_dims(d, w) == 2 &&
                  stanli_type_dim(d, w, 1) == 2);
  const int64_t L = stanli_data_declaration_type(d, 4);
  expect_true("a Cholesky factor is stored as a 3 x 3 matrix",
              stanli_type_kind_of(d, L) == STANLI_TYPE_MATRIX &&
                  stanli_type_dim(d, L, 0) == 3 &&
                  stanli_type_dim(d, L, 1) == 3);
  stanli_data_declarations_free(d);
}

// Complex data has its kind, rank and extents, though the runtime does not
// yet read it.
void expect_complex_data_declarations() {
  if (!stanli_has_embedded_stanc()) return;
  const Compilation c = compile(
      "data { int N; complex z; complex_vector[2] zv; complex_row_vector[N] zr;"
      "  complex_matrix[2, 3] zm; array[2] complex_row_vector[3] az;"
      "  array[2, N] complex_matrix[4, 5] am; }\n"
      "parameters { real mu; } model { mu ~ normal(0, 1); }\n",
      "complex_declarations.stan");
  char err[1024]{};
  stanli_data_declarations* d =
      c.ok ? stanli_data_declarations_new(c.mir.c_str(), err, sizeof err)
           : nullptr;
  if (d == nullptr) {
    ++failures;
    std::printf("FAIL complex declarations: %s %s\n", c.error.c_str(), err);
    return;
  }
  struct Want {
    stanli_type_kind kind;
    int64_t n_array_dims;
    std::vector<int64_t> dims;
  };
  const std::vector<Want> want = {
      {STANLI_TYPE_INT, 0, {}},
      {STANLI_TYPE_COMPLEX, 0, {}},
      {STANLI_TYPE_COMPLEX_VECTOR, 0, {2}},
      {STANLI_TYPE_COMPLEX_ROW_VECTOR, 0, {-1}},
      {STANLI_TYPE_COMPLEX_MATRIX, 0, {2, 3}},
      {STANLI_TYPE_COMPLEX_ROW_VECTOR, 1, {2, 3}},
      {STANLI_TYPE_COMPLEX_MATRIX, 2, {2, -1, 4, 5}}};
  expect_true("complex declaration count",
              stanli_data_declarations_n(d) == (int64_t)want.size());
  for (size_t i = 0; i < want.size(); ++i) {
    const int64_t t = stanli_data_declaration_type(d, (int64_t)i);
    bool ok = stanli_type_kind_of(d, t) == want[i].kind &&
              stanli_type_n_array_dims(d, t) == want[i].n_array_dims &&
              stanli_type_n_dims(d, t) == (int64_t)want[i].dims.size();
    for (size_t k = 0; ok && k < want[i].dims.size(); ++k)
      ok = stanli_type_dim(d, t, (int64_t)k) == want[i].dims[k];
    expect_true("complex declaration " + std::to_string(i), ok);
  }
  stanli_data_declarations_free(d);
}

// MIR compiled only to build a model may leave out a function the model
// cannot reach, as stanli_model_new_from_stan does.
void expect_compile_for_model_prunes_functions() {
  if (!stanli_has_embedded_stanc()) return;
  const char* code =
      "functions { real never_called_from_the_model(real x) { return x; } }\n"
      "parameters { real mu; } model { mu ~ normal(0, 1); }\n";
  stanli_compilation* full = abi9_compile_stan(code, nullptr, nullptr, 0);
  stanli_compilation* model =
      abi9_compile_stan_for_model(code, nullptr, nullptr, 0);
  const char* a = full ? stanli_compilation_mir(full) : nullptr;
  const char* b = model ? stanli_compilation_mir(model) : nullptr;
  expect_true("both compilations give MIR", a != nullptr && b != nullptr);
  if (a != nullptr && b != nullptr) {
    expect_true("the model MIR leaves the function out",
                std::strlen(b) < std::strlen(a));
  }
  stanli_compilation_free(full);
  stanli_compilation_free(model);
}

// The data block's declarations come from the MIR before any data: each
// variable's kind, rank and the extents that do not depend on data, with a
// tuple's parts as their own types.
void expect_data_declarations() {
  if (!stanli_has_embedded_stanc()) return;
  const Compilation c = compile(
      "data { int N; array[N] int y; real s; vector[3] v; row_vector[N] rv;"
      "  matrix[2, N] M; array[2, 3] vector[4] av; simplex[3] sx;"
      "  tuple(real, array[2] int) tp;"
      "  array[N] tuple(vector[2], tuple(int, matrix[2, 2])) atp;"
      "  array[2, 2] tuple(real, real) w; }\n"
      "parameters { real mu; } model { mu ~ normal(0, 1); }\n",
      "declarations.stan");
  char err[1024]{};
  stanli_data_declarations* d =
      c.ok ? stanli_data_declarations_new(c.mir.c_str(), err, sizeof err)
           : nullptr;
  if (d == nullptr) {
    ++failures;
    std::printf("FAIL data declarations: %s %s\n", c.error.c_str(), err);
    return;
  }
  struct Want {
    const char* name;
    stanli_type_kind kind;
    int64_t n_array_dims;
    std::vector<int64_t> dims;
  };
  const std::vector<Want> want = {{"N", STANLI_TYPE_INT, 0, {}},
                                  {"y", STANLI_TYPE_INT, 1, {-1}},
                                  {"s", STANLI_TYPE_REAL, 0, {}},
                                  {"v", STANLI_TYPE_VECTOR, 0, {3}},
                                  {"rv", STANLI_TYPE_ROW_VECTOR, 0, {-1}},
                                  {"M", STANLI_TYPE_MATRIX, 0, {2, -1}},
                                  {"av", STANLI_TYPE_VECTOR, 2, {2, 3, 4}},
                                  {"sx", STANLI_TYPE_VECTOR, 0, {3}},
                                  {"tp", STANLI_TYPE_TUPLE, 0, {}},
                                  {"atp", STANLI_TYPE_TUPLE, 1, {-1}},
                                  {"w", STANLI_TYPE_TUPLE, 2, {2, 2}}};
  const auto check = [&](const std::string& what, int64_t type,
                         stanli_type_kind kind, int64_t n_array_dims,
                         const std::vector<int64_t>& dims) {
    bool ok = stanli_type_kind_of(d, type) == kind &&
              stanli_type_n_array_dims(d, type) == n_array_dims &&
              stanli_type_n_dims(d, type) == (int64_t)dims.size();
    for (size_t k = 0; ok && k < dims.size(); ++k)
      ok = stanli_type_dim(d, type, (int64_t)k) == dims[k];
    expect_true("data declaration " + what, ok);
  };
  expect_true("data declaration count",
              stanli_data_declarations_n(d) == (int64_t)want.size());
  for (size_t i = 0;
       i < want.size() && i < (size_t)stanli_data_declarations_n(d); ++i) {
    const char* name = stanli_data_declaration_name(d, (int64_t)i);
    expect_true(std::string("data declaration name ") + want[i].name,
                name != nullptr && std::string(name) == want[i].name);
    check(want[i].name, stanli_data_declaration_type(d, (int64_t)i),
          want[i].kind, want[i].n_array_dims, want[i].dims);
  }
  const int64_t tp = stanli_data_declaration_type(d, 8);
  expect_true("tp has two parts", stanli_type_n_parts(d, tp) == 2);
  check("tp.1", stanli_type_part(d, tp, 0), STANLI_TYPE_REAL, 0, {});
  check("tp.2", stanli_type_part(d, tp, 1), STANLI_TYPE_INT, 1, {2});
  const int64_t atp = stanli_data_declaration_type(d, 9);
  check("atp.1", stanli_type_part(d, atp, 0), STANLI_TYPE_VECTOR, 0, {2});
  const int64_t inner = stanli_type_part(d, atp, 1);
  check("atp.2", inner, STANLI_TYPE_TUPLE, 0, {});
  check("atp.2.1", stanli_type_part(d, inner, 0), STANLI_TYPE_INT, 0, {});
  check("atp.2.2", stanli_type_part(d, inner, 1), STANLI_TYPE_MATRIX, 0,
        {2, 2});
  expect_true("a scalar has no parts", stanli_type_n_parts(d, 0) == 0);
  expect_true("an index past the end",
              stanli_data_declaration_name(d, 99) == nullptr &&
                  stanli_type_kind_of(d, 9999) == STANLI_TYPE_NONE &&
                  stanli_type_part(d, tp, 5) == -1);
  stanli_data_declarations_free(d);
  err[0] = '\0';
  expect_true("nonsense MIR is refused",
              stanli_data_declarations_new("(not a program)", err,
                                           sizeof err) == nullptr &&
                  err[0] != '\0');
}

// CmdStan evaluates a data-only expression in the model block on every
// log density, so a print in an ODE right-hand side runs on every gradient
// and never while the model is built. Preparation must not evaluate the
// solve once and keep its value.
void expect_callback_print_each_evaluation() {
  if (!stanli_has_embedded_stanc()) return;
  const Compilation c = compile(
      "functions { vector rhs(real t, vector y, real k) {"
      "  print(\"rhs called\"); return -k * y; } }\n"
      "data { vector[1] y0; array[1] real ts; real k; }\n"
      "parameters { real mu; }\n"
      "model { vector[1] y = ode_rk45(rhs, y0, 0, ts, k)[1];"
      "  mu ~ normal(y[1], 1); }\n",
      "ode_print.stan");
  stanli_capture_messages(1);
  char err[8192]{};
  stanli_model* model =
      c.ok ? stanli_model_new_with_opts(c.mir.c_str(),
                                        R"({"y0": [1], "ts": [0.1], "k": 1})",
                                        nullptr, err, sizeof err)
           : nullptr;
  if (model == nullptr) {
    stanli_capture_messages(0);
    ++failures;
    std::printf("FAIL ODE print model: %s %s\n", c.error.c_str(), err);
    return;
  }
  expect_true("an ODE callback does not print while the model is built",
              count_substring(take_messages(), "rhs called") == 0);
  double q = 0.1, lp = 0, grad = 0;
  size_t per_evaluation[2] = {0, 0};
  for (size_t& n : per_evaluation) {
    expect_true("ODE print model gradient",
                abi9_grad(model, &q, &lp, &grad) == 0);
    n = count_substring(take_messages(), "rhs called");
  }
  expect_true("an ODE callback prints on every evaluation",
              per_evaluation[0] > 0 && per_evaluation[1] == per_evaluation[0]);
  stanli_capture_messages(0);
  stanli_model_free(model);
}

// Transformed-data csr_extract_w(f(x)) executes an effectful f(x) exactly once
// in exact statement order, and preserves preceding prints when f(x) rejects.
void test_csr_extract_effect_order() {
  if (!stanli_has_embedded_stanc()) return;
  const char* data_json = R"({"x": [[1.0, 0.0], [0.0, 2.0]]})";
  {
    const Compilation c = compile(
        "functions {\n"
        "  matrix f(matrix x) {\n"
        "    print(\"IN_F\");\n"
        "    return 2 * x;\n"
        "  }\n"
        "}\n"
        "data { matrix[2, 2] x; }\n"
        "transformed data {\n"
        "  print(\"BEFORE\");\n"
        "  vector[2] w = csr_extract_w(f(x));\n"
        "  print(\"AFTER\");\n"
        "}\n"
        "parameters { real theta; }\n"
        "model { target += -0.5 * square(theta - sum(w)); }\n",
        "csr_extract_print_once.stan");
    expect_true("csr_extract print-once model compiles: " + c.error, c.ok);
    if (c.ok) {
      stanli_capture_messages(1);
      char err[8192]{};
      stanli_model* m = stanli_model_new_with_opts(c.mir.c_str(), data_json,
                                                   nullptr, err, sizeof err);
      const std::string msgs = take_messages();
      stanli_capture_messages(0);
      expect_true(std::string("csr_extract print-once constructs: ") + err,
                  m != nullptr);
      expect_eq("csr_extract prints BEFORE, IN_F once, AFTER", msgs,
                "BEFORE\nIN_F\nAFTER\n");
      if (m != nullptr) {
        double q = 6.0, lp = 0.0, grad = 0.0;
        expect_true("csr_extract print-once grad",
                    abi9_grad(m, &q, &lp, &grad) == 0);
        // 2 * [[1, 0], [0, 2]] has w = [2, 4], sum(w) = 6 => lp = 0 at q = 6.
        expect_near("csr_extract print-once lp", lp, 0.0);
        stanli_model_free(m);
      }
    }
  }
  {
    const Compilation c = compile(
        "functions {\n"
        "  matrix f(matrix x) {\n"
        "    print(\"IN_F\");\n"
        "    reject(\"CSR_BOOM\");\n"
        "    return 2 * x;\n"
        "  }\n"
        "}\n"
        "data { matrix[2, 2] x; }\n"
        "transformed data {\n"
        "  print(\"BEFORE\");\n"
        "  vector[2] w = csr_extract_w(f(x));\n"
        "}\n"
        "parameters { real theta; }\n"
        "model { target += -0.5 * square(theta); }\n",
        "csr_extract_reject_order.stan");
    expect_true("csr_extract reject model compiles: " + c.error, c.ok);
    if (c.ok) {
      stanli_capture_messages(1);
      char err[8192]{};
      stanli_model* m = stanli_model_new_with_opts(c.mir.c_str(), data_json,
                                                   nullptr, err, sizeof err);
      const std::string msgs = take_messages();
      stanli_capture_messages(0);
      expect_true("csr_extract rejecting f fails model construction",
                  m == nullptr);
      expect_true(std::string("csr_extract rejection names CSR_BOOM: ") + err,
                  std::string(err).find("CSR_BOOM") != std::string::npos);
      expect_eq("csr_extract rejecting f preserves BEFORE and IN_F prints",
                msgs, "BEFORE\nIN_F\n");
      if (m != nullptr) stanli_model_free(m);
    }
  }
}

// Concrete extent expressions inside user functions called from transformed
// data (both pure and effectful extent helpers).
void test_udf_concrete_extent_in_td() {
  if (!stanli_has_embedded_stanc()) return;
  const char* data_json = R"({"x": [2.0, 3.0]})";
  {
    const Compilation c = compile(
        "functions {\n"
        "  vector f(data vector x) {\n"
        "    print(\"IN_F\");\n"
        "    return rep_vector(1, to_int(sum(x)));\n"
        "  }\n"
        "  vector g(data vector x) {\n"
        "    vector[to_int(mean(x) * 2)] out = rep_vector(2, to_int(mean(x) * "
        "2));\n"
        "    return out;\n"
        "  }\n"
        "}\n"
        "data { vector[2] x; }\n"
        "transformed data {\n"
        "  print(\"BEFORE\");\n"
        "  vector[5] a = f(x);\n"
        "  vector[5] b = g(x);\n"
        "  print(\"AFTER\");\n"
        "}\n"
        "parameters { real theta; }\n"
        "model { target += -0.5 * square(theta - (sum(a) + sum(b))); }\n",
        "udf_concrete_extent_td.stan");
    expect_true("udf concrete extent td compiles: " + c.error, c.ok);
    if (c.ok) {
      stanli_capture_messages(1);
      char err[8192]{};
      stanli_model* m = stanli_model_new_with_opts(c.mir.c_str(), data_json,
                                                   nullptr, err, sizeof err);
      const std::string msgs = take_messages();
      stanli_capture_messages(0);
      expect_true(std::string("udf concrete extent td constructs: ") + err,
                  m != nullptr);
      expect_eq("udf concrete extent td prints BEFORE, IN_F once, AFTER", msgs,
                "BEFORE\nIN_F\nAFTER\n");
      if (m != nullptr) {
        double q = 15.0, lp = 0.0, grad = 0.0;
        expect_true("udf concrete extent td grad",
                    abi9_grad(m, &q, &lp, &grad) == 0);
        // sum(a) = 5, sum(b) = 10 => target = 0 at q = 15.
        expect_near("udf concrete extent td lp", lp, 0.0);
        stanli_model_free(m);
      }
    }
  }
  {
    const Compilation c = compile(
        "functions {\n"
        "  int get_n(data vector x) {\n"
        "    print(\"GET_N\");\n"
        "    return to_int(mean(x) * 2);\n"
        "  }\n"
        "  vector f(data vector x) {\n"
        "    return rep_vector(1, get_n(x));\n"
        "  }\n"
        "}\n"
        "data { vector[2] x; }\n"
        "transformed data {\n"
        "  print(\"BEFORE\");\n"
        "  vector[5] a = f(x);\n"
        "  print(\"AFTER\");\n"
        "}\n"
        "parameters { real theta; }\n"
        "model { target += -0.5 * square(theta - sum(a)); }\n",
        "udf_effectful_extent_td.stan");
    expect_true("udf effectful extent td compiles: " + c.error, c.ok);
    if (c.ok) {
      stanli_capture_messages(1);
      char err[8192]{};
      stanli_model* m = stanli_model_new_with_opts(c.mir.c_str(), data_json,
                                                   nullptr, err, sizeof err);
      const std::string msgs = take_messages();
      stanli_capture_messages(0);
      expect_true(std::string("udf effectful extent td constructs: ") + err,
                  m != nullptr);
      expect_eq("udf effectful extent td prints BEFORE, GET_N once, AFTER",
                msgs, "BEFORE\nGET_N\nAFTER\n");
      if (m != nullptr) {
        double q = 5.0, lp = 0.0, grad = 0.0;
        expect_true("udf effectful extent td grad",
                    abi9_grad(m, &q, &lp, &grad) == 0);
        expect_near("udf effectful extent td lp", lp, 0.0);
        stanli_model_free(m);
      }
    }
  }
}

// Tuple names as CmdStan's generated constrained_param_names and
// unconstrained_param_names spell them: ':' before a slot, '.' before an
// index, a simplex's free values one fewer.
void test_tuple_names() {
  if (!stanli_has_embedded_stanc()) return;
  const Compilation c = compile(
      "parameters { tuple(real, array[2] real<lower=0>) tp;"
      "  tuple(simplex[3], real) ts; }\n"
      "transformed parameters { tuple(real<lower=0>, real) tt ="
      "  (tp.2[1], ts.2); }\n"
      "model { tp.1 ~ normal(0, 1); tp.2 ~ exponential(1);"
      "  ts.2 ~ normal(ts.1[1], 1); }\n"
      "generated quantities { array[2] tuple(real, int) g;"
      "  for (i in 1:2) g[i] = (tp.1 * i, i); }\n",
      "tuples.stan");
  expect_true("tuple model compiles: " + c.error, c.ok);
  if (!c.ok) return;
  char message[256] = "";
  char* payload = abi9_bridgestan_data(nullptr, c.mir.c_str(), "tuples",
                                       message, sizeof message);
  expect_true(std::string("tuple payload: ") + message, payload != nullptr);
  if (payload == nullptr) return;
  char* err = nullptr;
  bs_model* m = bs_model_construct(payload, 1, &err);
  stanli_string_free(payload);
  expect_true(std::string("tuple model constructs: ") + (err ? err : ""),
              m != nullptr);
  bs_free_error_msg(err);
  err = nullptr;
  if (m == nullptr) return;
  expect_eq("tuple bs_param_unc_names", bs_param_unc_names(m),
            "tp:1,tp:2.1,tp:2.2,ts:1.1,ts:1.2,ts:2");
  expect_eq("tuple bs_param_names(F,F)", bs_param_names(m, false, false),
            "tp:1,tp:2.1,tp:2.2,ts:1.1,ts:1.2,ts:1.3,ts:2");
  expect_eq("tuple bs_param_names(T,F)", bs_param_names(m, true, false),
            "tp:1,tp:2.1,tp:2.2,ts:1.1,ts:1.2,ts:1.3,ts:2,tt:1,tt:2");
  expect_eq("tuple bs_param_names(F,T)", bs_param_names(m, false, true),
            "tp:1,tp:2.1,tp:2.2,ts:1.1,ts:1.2,ts:1.3,ts:2,g.1:1,g.1:2,"
            "g.2:1,g.2:2");
  expect_eq("tuple bs_param_names(T,T)", bs_param_names(m, true, true),
            "tp:1,tp:2.1,tp:2.2,ts:1.1,ts:1.2,ts:1.3,ts:2,tt:1,tt:2,g.1:1,"
            "g.1:2,g.2:1,g.2:2");
  // A constrained draw goes back through unconstrain, which reads each
  // tuple leaf by its name.
  const double q[6] = {0.3, -0.2, 0.4, 0.1, -0.5, 0.7};
  double theta[7], back[6];
  const bool ok =
      bs_param_constrain(m, false, false, q, theta, nullptr, &err) == 0 &&
      bs_param_unconstrain(m, theta, back, &err) == 0;
  expect_true(std::string("tuple constrain round trip: ") + (err ? err : ""),
              ok);
  bs_free_error_msg(err);
  for (int i = 0; ok && i < 6; ++i)
    expect_near("tuple unconstrain q[" + std::to_string(i) + "]", back[i],
                q[i]);
  bs_model_destruct(m);
}

// bs_param_constrain(include_tp = false, include_gq = false) runs neither the
// model block nor generated quantities, as BridgeStan's write_array does
// not, so a reject in either goes unseen at mu = 1 and mu = 0.5. (A point
// where both reject, a transformed parameter out of bounds, and a model
// block reject on the interpreter path still fail; BridgeStan would
// succeed there.)
void test_bridgestan_constrain_skips_blocks() {
  if (!stanli_has_embedded_stanc()) return;
  const Compilation c = compile(
      "parameters { real mu; }\n"
      "transformed parameters { real<lower=0> t = mu; }\n"
      "model { if (mu > 0.4 && mu < 0.6) reject(\"m\"); mu ~ normal(0, 1); }\n"
      "generated quantities { if (mu > 0.9) reject(\"x\"); }\n",
      "skip_blocks.stan");
  expect_true("skip-blocks model compiles: " + c.error, c.ok);
  if (!c.ok) return;
  char message[256] = "";
  char* payload = abi9_bridgestan_data(nullptr, c.mir.c_str(), "skip", message,
                                       sizeof message);
  char* err = nullptr;
  bs_model* m = payload ? bs_model_construct(payload, 1, &err) : nullptr;
  stanli_string_free(payload);
  expect_true(std::string("skip-blocks model constructs: ") + message +
                  (err ? err : ""),
              m != nullptr);
  bs_free_error_msg(err);
  err = nullptr;
  if (m == nullptr) return;
  for (double mu : {1.0, 0.5}) {
    double theta = 0;
    const int rc =
        bs_param_constrain(m, false, false, &mu, &theta, nullptr, &err);
    expect_true("constrain without tp or gq at mu = " + std::to_string(mu) +
                    ": " + (err ? err : ""),
                rc == 0 && theta == mu);
    bs_free_error_msg(err);
    err = nullptr;
  }
  bs_model_destruct(m);
}

// An array of tuples as parameters, nested and constrained. The names, the
// constrained draw at q and the log density come from reference BridgeStan
// 2.9.0 on the same model; the unconstrained values are one block per
// declared parameter, element by element as stanc3 reads them.

void test_one_tuple_calls_and_effects() {
  if (!stanli_has_embedded_stanc()) return;

  // 1-tuple-returning functions (plain, nested, and array of 1-tuples).
  {
    const Compilation c = compile(
        "functions {\n"
        "  tuple(real,) single_real(real x) { return (x + 1.0,); }\n"
        "  tuple(tuple(real,),) nested_single(real x) { return ((2.0 * x,),); "
        "}\n"
        "  array[] tuple(real,) arr_single(real x) { return {(x,), (3.0 * "
        "x,)}; }\n"
        "}\n"
        "parameters { real x; }\n"
        "model {\n"
        "  tuple(real,) a = single_real(x);\n"
        "  tuple(tuple(real,),) b = nested_single(x);\n"
        "  array[2] tuple(real,) c = arr_single(x);\n"
        "  real s = a.1 + b.1.1 + c[1].1 + c[2].1;\n"
        "  target += -0.5 * square(s);\n"
        "}\n",
        "one_tuple_calls.stan");
    expect_true("1-tuple model compiles: " + c.error, c.ok);
    if (c.ok) {
      char message[256] = "";
      char* payload = abi9_bridgestan_data(
          nullptr, c.mir.c_str(), "one_tuple_calls", message, sizeof message);
      expect_true(std::string("1-tuple payload: ") + message,
                  payload != nullptr);
      if (payload != nullptr) {
        char* err = nullptr;
        bs_model* m = bs_model_construct(payload, 1, &err);
        stanli_string_free(payload);
        expect_true(std::string("1-tuple construct: ") + (err ? err : ""),
                    m != nullptr);
        bs_free_error_msg(err);
        err = nullptr;
        if (m != nullptr) {
          const double q[1] = {1.5};
          double lp = 0.0;
          double grad[1] = {0.0};
          const bool ok =
              bs_log_density_gradient(m, true, true, q, &lp, grad, &err) == 0;
          expect_true(std::string("1-tuple log_prob_grad: ") + (err ? err : ""),
                      ok);
          bs_free_error_msg(err);
          // s = 7*x + 1 = 11.5 => lp = -66.125, grad = -80.5
          expect_near("1-tuple log_prob", lp, -66.125);
          expect_near("1-tuple grad", grad[0], -80.5);
          bs_model_destruct(m);
        }
      }
    }
  }

  // Side-effect retention in foreach over tuple array and indexed tuple
  // projection.
  {
    const Compilation c = compile(
        "functions {\n"
        "  real bump_lp(real x) {\n"
        "    target += -square(x);\n"
        "    return x;\n"
        "  }\n"
        "}\n"
        "parameters { real x; }\n"
        "model {\n"
        "  real acc = 0.0;\n"
        "  for (el in {(1, bump_lp(x)), (2, bump_lp(x))}) {\n"
        "    acc += el.1;\n"
        "  }\n"
        "  real v = {(1.0, bump_lp(x))}[1].1;\n"
        "  target += -0.5 * square(x) + 0.0 * (acc + v);\n"
        "}\n",
        "tuple_effects.stan");
    expect_true("tuple effects model compiles: " + c.error, c.ok);
    if (c.ok) {
      char message[256] = "";
      char* payload = abi9_bridgestan_data(
          nullptr, c.mir.c_str(), "tuple_effects", message, sizeof message);
      expect_true(std::string("tuple effects payload: ") + message,
                  payload != nullptr);
      if (payload != nullptr) {
        char* err = nullptr;
        bs_model* m = bs_model_construct(payload, 1, &err);
        stanli_string_free(payload);
        expect_true(std::string("tuple effects construct: ") + (err ? err : ""),
                    m != nullptr);
        bs_free_error_msg(err);
        err = nullptr;
        if (m != nullptr) {
          const double q[1] = {2.0};
          double lp = 0.0;
          double grad[1] = {0.0};
          const bool ok =
              bs_log_density_gradient(m, true, true, q, &lp, grad, &err) == 0;
          expect_true(
              std::string("tuple effects log_prob_grad: ") + (err ? err : ""),
              ok);
          bs_free_error_msg(err);
          // 3 * (-x^2) + (-0.5 * x^2) = -3.5 * x^2; at x=2: lp=-14, grad=-14
          expect_near("tuple effects log_prob", lp, -14.0);
          expect_near("tuple effects grad", grad[0], -14.0);
          bs_model_destruct(m);
        }
      }
    }
  }
}

void test_tuple_array_rng_order() {
  if (!stanli_has_embedded_stanc()) return;

  const Compilation tuple_c = compile(
      "parameters { real x; }\n"
      "model { x ~ std_normal(); }\n"
      "generated quantities {\n"
      "  array[2] tuple(real, real) a = {\n"
      "    (normal_rng(0, 1), normal_rng(10, 1)),\n"
      "    (normal_rng(100, 1), normal_rng(1000, 1))\n"
      "  };\n"
      "}\n",
      "tuple_rng_order.stan");
  const Compilation ref_c = compile(
      "parameters { real x; }\n"
      "model { x ~ std_normal(); }\n"
      "generated quantities {\n"
      "  real r1 = normal_rng(0, 1);\n"
      "  real r2 = normal_rng(10, 1);\n"
      "  real r3 = normal_rng(100, 1);\n"
      "  real r4 = normal_rng(1000, 1);\n"
      "}\n",
      "ref_rng_order.stan");
  expect_true("tuple rng order compiles: " + tuple_c.error, tuple_c.ok);
  expect_true("ref rng order compiles: " + ref_c.error, ref_c.ok);
  if (!tuple_c.ok || !ref_c.ok) return;

  auto draw_gq = [&](const std::string& mir, const char* name) {
    std::vector<double> out;
    char message[256] = "";
    char* payload = abi9_bridgestan_data(nullptr, mir.c_str(), name, message,
                                         sizeof message);
    expect_true(std::string(name) + " payload: " + message, payload != nullptr);
    if (payload == nullptr) return out;
    char* err = nullptr;
    bs_model* m = bs_model_construct(payload, 1, &err);
    stanli_string_free(payload);
    expect_true(std::string(name) + " construct: " + (err ? err : ""),
                m != nullptr);
    bs_free_error_msg(err);
    err = nullptr;
    if (m == nullptr) return out;
    const double q[1] = {0.25};
    out.assign((size_t)bs_param_num(m, false, true), 0.0);
    bs_rng* rng = bs_rng_construct(12345, &err);
    expect_true(std::string(name) + " rng: " + (err ? err : ""),
                rng != nullptr);
    bs_free_error_msg(err);
    err = nullptr;
    if (rng != nullptr) {
      const bool ok =
          bs_param_constrain(m, false, true, q, out.data(), rng, &err) == 0;
      expect_true(std::string(name) + " constrain: " + (err ? err : ""), ok);
      bs_free_error_msg(err);
      bs_rng_destruct(rng);
    }
    bs_model_destruct(m);
    return out;
  };

  const std::vector<double> got = draw_gq(tuple_c.mir, "tuple_rng_order");
  const std::vector<double> ref = draw_gq(ref_c.mir, "ref_rng_order");
  expect_true("tuple rng order output size == 5",
              got.size() == 5 && ref.size() == 5);
  if (got.size() == 5 && ref.size() == 5) {
    // [0] is x; [1..4] are a.1:1, a.1:2, a.2:1, a.2:2 in row-major order.
    for (size_t i = 1; i < 5; ++i) {
      expect_true("tuple rng draw " + std::to_string(i) + " exact match",
                  got[i] == ref[i]);
    }
  }
}

void test_tuple_eval_order_pre_and_index() {
  if (!stanli_has_embedded_stanc()) return;

  const Compilation tuple_c = compile(
      "functions {\n"
      "  tuple(real,) f_rng() { return (normal_rng(0, 1),); }\n"
      "  tuple(real, real) f2_rng() {\n"
      "    return (normal_rng(0, 1), normal_rng(0, 1));\n"
      "  }\n"
      "  int idx_rng() {\n"
      "    real r = normal_rng(0, 1);\n"
      "    return r == r ? 1 : 1;\n"
      "  }\n"
      "}\n"
      "parameters { real x; }\n"
      "model { x ~ std_normal(); }\n"
      "generated quantities {\n"
      "  array[2] tuple(real,) a1 = {(normal_rng(0, 1),), f_rng()};\n"
      "  array[1] tuple(tuple(real, real),) a2 = {((normal_rng(0, 1), "
      "f_rng().1),)};\n"
      "  array[2] tuple(real, real) a3 = {(normal_rng(0, 1), normal_rng(0, "
      "1)), f2_rng()};\n"
      "  real v1 = {(normal_rng(0, 1), 1.0), (2.0, 3.0)}[idx_rng()].1;\n"
      "  real v2 = {(normal_rng(0, 1),), (2.0,)}[idx_rng()].1;\n"
      "}\n",
      "tuple_eval_order.stan");

  const Compilation ref_c = compile(
      "parameters { real x; }\n"
      "model { x ~ std_normal(); }\n"
      "generated quantities {\n"
      "  real d1 = normal_rng(0, 1);\n"
      "  real d2 = normal_rng(0, 1);\n"
      "  real d3 = normal_rng(0, 1);\n"
      "  real d4 = normal_rng(0, 1);\n"
      "  real d5 = normal_rng(0, 1);\n"
      "  real d6 = normal_rng(0, 1);\n"
      "  real d7 = normal_rng(0, 1);\n"
      "  real d8 = normal_rng(0, 1);\n"
      "  real d9 = normal_rng(0, 1);\n"
      "  real skip1 = normal_rng(0, 1);\n"
      "  real d10 = normal_rng(0, 1);\n"
      "  real skip2 = normal_rng(0, 1);\n"
      "  array[2] real a1_1 = {d1, d2};\n"
      "  array[1] real a2_1 = {d3};\n"
      "  array[1] real a2_2 = {d4};\n"
      "  array[4] real a3_flat = {d5, d6, d7, d8};\n"
      "  real v1 = d9;\n"
      "  real v2 = d10;\n"
      "}\n",
      "ref_eval_order.stan");

  auto draw_gq = [](const std::string& mir, const char* name) {
    std::vector<double> out;
    char message[256] = "";
    char* payload = abi9_bridgestan_data(nullptr, mir.c_str(), name, message,
                                         sizeof message);
    expect_true(std::string(name) + " payload: " + message, payload != nullptr);
    if (payload == nullptr) return out;
    char* err = nullptr;
    bs_model* m = bs_model_construct(payload, 1, &err);
    stanli_string_free(payload);
    expect_true(std::string(name) + " construct: " + (err ? err : ""),
                m != nullptr);
    bs_free_error_msg(err);
    err = nullptr;
    if (m != nullptr) {
      const int n = bs_param_num(m, false, true);
      out.assign(static_cast<size_t>(n), 0.0);
      bs_rng* rng = bs_rng_construct(4242, &err);
      bs_free_error_msg(err);
      err = nullptr;
      const double q[1] = {0.25};
      const bool ok =
          bs_param_constrain(m, false, true, q, out.data(), rng, &err) == 0;
      expect_true(std::string(name) + " constrain: " + (err ? err : ""), ok);
      bs_free_error_msg(err);
      bs_rng_destruct(rng);
      bs_model_destruct(m);
    }
    return out;
  };

  const std::vector<double> got = draw_gq(tuple_c.mir, "tuple_eval_order");
  const std::vector<double> ref = draw_gq(ref_c.mir, "ref_eval_order");
  // tuple_c outputs: x, a1(2), a2(2), a3(4), v1, v2 => 11
  // ref_c outputs: x, d1..d10, skip1, skip2 (12), then a1_1..v2 (10) => 23
  expect_true("tuple eval order sizes", got.size() == 11 && ref.size() == 23);
  if (got.size() == 11 && ref.size() == 23) {
    for (size_t i = 0; i < 10; ++i) {
      expect_true("tuple eval order output[" + std::to_string(i) + "] exact",
                  got[1 + i] == ref[13 + i]);
    }
  }
}

void test_tuple_projection_preserves_errors() {
  if (!stanli_has_embedded_stanc()) return;

  auto run_log_density = [](const char* label, const char* stan,
                            const char* data_json, double* out_lp,
                            std::string* out_err) -> int {
    const Compilation c = compile(stan, label);
    char message[256] = "";
    char* payload = abi9_bridgestan_data(data_json, c.mir.c_str(), label,
                                         message, sizeof message);
    expect_true(std::string(label) + " payload: " + message,
                payload != nullptr);
    if (payload == nullptr) return -999;
    char* err = nullptr;
    bs_model* m = bs_model_construct(payload, 1, &err);
    stanli_string_free(payload);
    expect_true(std::string(label) + " construct: " + (err ? err : ""),
                m != nullptr);
    bs_free_error_msg(err);
    err = nullptr;
    if (m == nullptr) return -999;
    const double q[1] = {0.5};
    double lp = 0.0;
    const int rc = bs_log_density(m, true, true, q, &lp, &err);
    if (out_lp) *out_lp = lp;
    if (out_err) *out_err = err ? std::string(err) : std::string();
    bs_free_error_msg(err);
    bs_model_destruct(m);
    return rc;
  };

  auto expect_log_density_rejects =
      [&](const char* label, const char* stan, const char* data_json,
          const std::vector<std::string>& expected_any) {
        std::string err;
        const int rc = run_log_density(label, stan, data_json, nullptr, &err);
        bool matched = false;
        for (const auto& sub : expected_any) {
          if (err.find(sub) != std::string::npos) {
            matched = true;
            break;
          }
        }
        expect_true(std::string(label) +
                        " must reject with expected error, got rc=" +
                        std::to_string(rc) + " err=" + err,
                    rc != 0 && !err.empty() && matched);
      };

  auto expect_log_density_near = [&](const char* label, const char* stan,
                                     const char* data_json,
                                     double expected_lp) {
    double lp = 0.0;
    std::string err;
    const int rc = run_log_density(label, stan, data_json, &lp, &err);
    expect_true(std::string(label) + " must succeed, got rc=" +
                    std::to_string(rc) + " err=" + err,
                rc == 0 && std::isfinite(lp));
    if (rc == 0) {
      expect_near(label, lp, expected_lp);
    }
  };

  // Sanity check: valid input succeeds with the exact same bs_log_density call.
  expect_log_density_near("tuple proj valid",
                          "data { array[1] real y; }\n"
                          "parameters { real x; }\n"
                          "model {\n"
                          "  real a = (x, y[1]).1;\n"
                          "  target += -0.5 * square(a);\n"
                          "}\n",
                          "{\"y\": [1.0]}", -0.125);

  expect_log_density_rejects("tuple proj OOB",
                             "data { array[1] real y; }\n"
                             "parameters { real x; }\n"
                             "model {\n"
                             "  real a = (x, y[2]).1;\n"
                             "  target += -0.5 * square(a);\n"
                             "}\n",
                             "{\"y\": [1.0]}", {"out of range", "index"});

  expect_log_density_rejects("tuple proj rejecting lpdf",
                             "parameters { real x; }\n"
                             "model {\n"
                             "  real a = (x, normal_lpdf(0 | 0, -1)).1;\n"
                             "  target += -0.5 * square(a);\n"
                             "}\n",
                             "{}", {"scale", "normal_lpdf", "positive"});

  expect_log_density_rejects("tuple foreach/FnLength OOB",
                             "data { array[1] real y; }\n"
                             "parameters { real x; }\n"
                             "model {\n"
                             "  real a = 0.0;\n"
                             "  for (el in {(x, y[2])}) { a += el.1; }\n"
                             "  target += -0.5 * square(a);\n"
                             "}\n",
                             "{\"y\": [1.0]}", {"out of range", "index"});

  expect_log_density_rejects(
      "tuple foreach/FnLength rejecting lpdf",
      "parameters { real x; }\n"
      "model {\n"
      "  real a = 0.0;\n"
      "  for (el in {(x, normal_lpdf(0 | 0, -1))}) { a += el.1; }\n"
      "  target += -0.5 * square(a);\n"
      "}\n",
      "{}", {"scale", "normal_lpdf", "positive"});

  // Nested hoisted OOB in discarded tuple component must survive O1 DCE.
  expect_log_density_rejects(
      "tuple nested hoisted OOB",
      "functions {\n"
      "  tuple(real, real) pair(real v) { return (v, v); }\n"
      "}\n"
      "data { array[1] real y; }\n"
      "parameters { real x; }\n"
      "model {\n"
      "  real a = ((y[2], pair(x)), x).2;\n"
      "  target += -0.5 * square(a);\n"
      "}\n",
      "{\"y\": [1.0]}", {"out of range", "index"});

  // Slice bounds a[lo():hi()] must evaluate lo() strictly before hi() even
  // when hoisted by a later tuple expression.
  expect_log_density_rejects(
      "slice bounds lo before hi",
      "functions {\n"
      "  int lo_fn() { reject(\"lo_first\"); return 1; }\n"
      "  int hi_fn() { reject(\"hi_second\"); return 2; }\n"
      "  tuple(real, real) pair(real v) { return (v, v); }\n"
      "}\n"
      "parameters { real x; }\n"
      "model {\n"
      "  array[3] real a = {1.0, 2.0, 3.0};\n"
      "  real v = (a[lo_fn():hi_fn()][1], pair(x).1).2;\n"
      "  target += -0.5 * square(v);\n"
      "}\n",
      "{}", {"lo_first"});

  // Indexed assignment a[idx()] = rhs().1 must evaluate rhs() before idx(),
  // matching scalar Stanli runtime evaluation order.
  expect_log_density_rejects(
      "indexed assign rhs tuple before idx",
      "functions {\n"
      "  int idx_fn() { reject(\"idx_second\"); return 1; }\n"
      "  tuple(real, real) rhs_tup() { reject(\"rhs_first\"); return (1.0, "
      "2.0); }\n"
      "}\n"
      "parameters { real x; }\n"
      "model {\n"
      "  array[2] real a = {1.0, 2.0};\n"
      "  a[idx_fn()] = rhs_tup().1;\n"
      "  target += -0.5 * square(x) + 0.0 * a[1];\n"
      "}\n",
      "{}", {"rhs_first"});

  expect_log_density_rejects(
      "indexed assign rhs scalar before idx tuple",
      "functions {\n"
      "  tuple(int,) idx_tup() { reject(\"idx_second\"); return (1,); }\n"
      "  real rhs_fn() { reject(\"rhs_first\"); return 1.0; }\n"
      "}\n"
      "parameters { real x; }\n"
      "model {\n"
      "  array[2] real a = {1.0, 2.0};\n"
      "  a[idx_tup().1] = rhs_fn();\n"
      "  target += -0.5 * square(x) + 0.0 * a[1];\n"
      "}\n",
      "{}", {"rhs_first"});

  // For loop with tuple upper bound must re-evaluate upper on each iteration
  // (matching scalar Stan) and handle continue properly.
  expect_log_density_near("for loop dynamic tuple upper bound",
                          "functions {\n"
                          "  tuple(int, int) cap(int n) { return (n, n); }\n"
                          "}\n"
                          "parameters { real x; }\n"
                          "model {\n"
                          "  int n = 3;\n"
                          "  real iters = 0.0;\n"
                          "  for (i in 1:cap(n).1) {\n"
                          "    iters += 1.0;\n"
                          "    n = 1;\n"
                          "  }\n"
                          "  int m = 3;\n"
                          "  real cont_sum = 0.0;\n"
                          "  for (i in 1:cap(m).1) {\n"
                          "    if (i == 2) continue;\n"
                          "    cont_sum += i;\n"
                          "  }\n"
                          "  target += -0.5 * square(x) + iters + cont_sum;\n"
                          "}\n",
                          "{}", -0.125 + 1.0 + 4.0);
}

void test_include_error_no_fd_leak() {
  if (!stanli_has_embedded_stanc()) return;

  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() /
                       ("stanli_inc_fd_test_" + std::to_string(std::rand()));
  fs::create_directories(dir);
  const fs::path inc_file = dir / "bad_inc.stan";
  {
    std::ofstream out(inc_file);
    out << "real broken_syntax = ;\n";
  }
  const std::string dir_str = dir.string();
  const char* paths[1] = {dir_str.c_str()};
  const char* code =
      "#include <bad_inc.stan>\n"
      "parameters { real y; }\n"
      "model { y ~ std_normal(); }\n";

  // Warm up with a successful simple compile (no #include) so any one-time
  // runtime initialization FDs are already open before baseline measurement.
  {
    stanli_compilation* warm = abi9_compile_stan(
        "parameters { real x; } model { x ~ normal(0, 1); }\n", "warmup.stan",
        nullptr, 0);
    expect_true("warmup compile succeeded",
                warm != nullptr && stanli_compilation_mir(warm) != nullptr);
    stanli_compilation_free(warm);
  }

  auto compile_failing_include = [&]() {
    stanli_compilation* c = abi9_compile_stan(code, "inc_err.stan", paths, 1);
    expect_true("include error returned compilation object", c != nullptr);
    if (c != nullptr) {
      const char* err = stanli_compilation_error(c);
      expect_true("include error failed as expected",
                  stanli_compilation_mir(c) == nullptr && err != nullptr);
      if (err != nullptr) {
        expect_true("include error mentions bad_inc.stan",
                    std::string(err).find("bad_inc.stan") != std::string::npos);
      }
      stanli_compilation_free(c);
    }
  };

#if defined(__linux__) || defined(__APPLE__)
  auto count_open_fds = []() {
    size_t n = 0;
#ifdef __linux__
    const char* fd_dir = "/proc/self/fd";
#else
    const char* fd_dir = "/dev/fd";
#endif
    for (const auto& entry : fs::directory_iterator(fd_dir)) {
      (void)entry;
      ++n;
    }
    return n;
  };
  const size_t base_fds = count_open_fds();
  compile_failing_include();
  const size_t after_one = count_open_fds();
  expect_true(
      "single failing #include leaked FDs: base=" + std::to_string(base_fds) +
          " after_one=" + std::to_string(after_one),
      after_one == base_fds);
  for (int i = 0; i < 40; ++i) compile_failing_include();
  const size_t after_many = count_open_fds();
  expect_true(
      "repeated failing #include leaked FDs: base=" + std::to_string(base_fds) +
          " after_many=" + std::to_string(after_many),
      after_many == base_fds);
#elif defined(_WIN32)
  compile_failing_include();
  std::error_code rm_ec;
  const bool removed = fs::remove(inc_file, rm_ec);
  expect_true("Windows remove of included file after error succeeded",
              removed && !rm_ec);
#else
  for (int i = 0; i < 5; ++i) compile_failing_include();
#endif

  std::error_code ec;
  fs::remove_all(dir, ec);
}

void test_tuple_array_parameters() {
  if (!stanli_has_embedded_stanc()) return;
  const Compilation c = compile(
      "data { int K; }\n"
      "parameters {\n"
      "  array[2, 2] tuple(real<lower=0>, simplex[3]) g;\n"
      "  array[2] tuple(real, array[K] tuple(real, cholesky_factor_corr[2])) "
      "n;\n"
      "}\n"
      "model {\n"
      "  for (i in 1:2) {\n"
      "    for (j in 1:2) {\n"
      "      g[i, j].1 ~ exponential(1);\n"
      "      g[i, j].2 ~ dirichlet([1, 2, 3]');\n"
      "    }\n"
      "    n[i].1 ~ normal(0, 1);\n"
      "    for (k in 1:K) n[i].2[k].1 ~ normal(n[i].1, 1);\n"
      "  }\n"
      "}\n"
      "generated quantities { real s = g[2, 1].1 + n[2].2[K].2[2, 1]; }\n",
      "tuple_array_parameters.stan");
  expect_true("tuple array model compiles: " + c.error, c.ok);
  if (!c.ok) return;
  char message[256] = "";
  char* payload = abi9_bridgestan_data("{\"K\": 2}", c.mir.c_str(), "small",
                                       message, sizeof message);
  expect_true(std::string("tuple array payload: ") + message,
              payload != nullptr);
  if (payload == nullptr) return;
  char* err = nullptr;
  bs_model* m = bs_model_construct(payload, 1, &err);
  stanli_string_free(payload);
  expect_true(std::string("tuple array model constructs: ") + (err ? err : ""),
              m != nullptr);
  bs_free_error_msg(err);
  err = nullptr;
  if (m == nullptr) return;
  expect_eq("tuple array bs_param_unc_names", bs_param_unc_names(m),
            "g.1.1:1,g.1.1:2.1,g.1.1:2.2,g.2.1:1,g.2.1:2.1,g.2.1:2.2,g.1."
            "2:1,g.1.2:2.1,g.1.2:2.2,g.2.2:1,g.2.2:2.1,g.2.2:2.2,n.1:1,n."
            "1:2.1:1,n.1:2.1:2.1,n.1:2.2:1,n.1:2.2:2.1,n.2:1,n.2:2.1:1,n."
            "2:2.1:2.1,n.2:2.2:1,n.2:2.2:2.1");
  expect_eq("tuple array bs_param_names(T,T)", bs_param_names(m, true, true),
            "g.1.1:1,g.1.1:2.1,g.1.1:2.2,g.1.1:2.3,g.2.1:1,g.2.1:2.1,g.2."
            "1:2.2,g.2.1:2.3,g.1.2:1,g.1.2:2.1,g.1.2:2.2,g.1.2:2.3,g.2.2:"
            "1,g.2.2:2.1,g.2.2:2.2,g.2.2:2.3,n.1:1,n.1:2.1:1,n.1:2.1:2.1."
            "1,n.1:2.1:2.2.1,n.1:2.1:2.1.2,n.1:2.1:2.2.2,n.1:2.2:1,n.1:2."
            "2:2.1.1,n.1:2.2:2.2.1,n.1:2.2:2.1.2,n.1:2.2:2.2.2,n.2:1,n.2:"
            "2.1:1,n.2:2.1:2.1.1,n.2:2.1:2.2.1,n.2:2.1:2.1.2,n.2:2.1:2.2."
            "2,n.2:2.2:1,n.2:2.2:2.1.1,n.2:2.2:2.2.1,n.2:2.2:2.1.2,n.2:2."
            "2:2.2.2,s");
  const std::vector<double> q = {
      -0.30000000000000004, -0.2, -0.1, 0.0, 0.1, 0.2, 0.30000000000000004,
      -0.30000000000000004, -0.2, -0.1, 0.0, 0.1, 0.2, 0.30000000000000004,
      -0.30000000000000004, -0.2, -0.1, 0.0, 0.1, 0.2, 0.30000000000000004,
      -0.30000000000000004};
  const std::vector<double> want_theta = {0.7408182206817179,
                                          0.2755664322331399,
                                          0.36564811822927296,
                                          0.3587854495375871,
                                          1.0,
                                          0.3849957794836783,
                                          0.3342238625477446,
                                          0.2807803579685771,
                                          1.3498588075760032,
                                          0.24343208139547043,
                                          0.3720774553179327,
                                          0.3844904632865969,
                                          0.9048374180359595,
                                          0.34665307605488577,
                                          0.34665307605488577,
                                          0.3066938478902284,
                                          0.2,
                                          0.30000000000000004,
                                          1.0,
                                          -0.29131261245159096,
                                          0.0,
                                          0.9566279119002483,
                                          -0.2,
                                          1.0,
                                          -0.09966799462495582,
                                          0.0,
                                          0.9950207489532265,
                                          0.0,
                                          0.1,
                                          1.0,
                                          0.197375320224904,
                                          0.0,
                                          0.9803279976447253,
                                          0.30000000000000004,
                                          1.0,
                                          -0.29131261245159096,
                                          0.0,
                                          0.9566279119002483};
  expect_true("tuple array unconstrained size",
              bs_param_unc_num(m) == (int)q.size());
  expect_true("tuple array constrained size",
              bs_param_num(m, false, false) == (int)want_theta.size());
  std::vector<double> theta((size_t)bs_param_num(m, false, false)),
      back(q.size());
  bool ok = bs_param_constrain(m, false, false, q.data(), theta.data(), nullptr,
                               &err) == 0;
  expect_true(std::string("tuple array constrain: ") + (err ? err : ""), ok);
  bs_free_error_msg(err);
  err = nullptr;
  for (size_t i = 0; ok && i < theta.size(); ++i)
    expect_near("tuple array theta[" + std::to_string(i) + "]", theta[i],
                want_theta[i]);
  double lp = 0;
  std::vector<double> grad(q.size());
  ok = bs_log_density_gradient(m, true, true, q.data(), &lp, grad.data(),
                               &err) == 0;
  expect_true(std::string("tuple array gradient: ") + (err ? err : ""), ok);
  bs_free_error_msg(err);
  err = nullptr;
  expect_near("tuple array log density", lp, -28.59525869328727);
  ok = bs_param_unconstrain(m, theta.data(), back.data(), &err) == 0;
  expect_true(std::string("tuple array unconstrain: ") + (err ? err : ""), ok);
  bs_free_error_msg(err);
  err = nullptr;
  for (size_t i = 0; ok && i < q.size(); ++i)
    expect_near("tuple array round trip q[" + std::to_string(i) + "]", back[i],
                q[i]);
  // The same draw as JSON, an array of tuples an array of objects keyed by
  // slot. CmdStan's JSON reader stores a multidimensional array of tuples
  // nesting order first while stanc3 reads it first index fastest, so
  // CmdStan takes g[1, 2] from where this document puts g[2, 1]; reference
  // BridgeStan 2.9.0 gives these free values for it, and so must stanli.
  const std::vector<double> want_json = {-0.3,
                                         -0.20000000000000007,
                                         -0.10000000000000007,
                                         0.30000000000000004,
                                         -0.3000000000000001,
                                         -0.20000000000000007,
                                         0.0,
                                         0.10000000000000012,
                                         0.20000000000000015,
                                         -0.10000000000000006,
                                         0.0,
                                         0.0999999999999999,
                                         0.2,
                                         0.30000000000000004,
                                         -0.30000000000000004,
                                         -0.2,
                                         -0.09999999999999999,
                                         0.0,
                                         0.1,
                                         0.2,
                                         0.30000000000000004,
                                         -0.30000000000000004};
  std::string json = "{\"g\": [";
  for (int i = 0; i < 2; ++i) {
    json += i ? ", [" : "[";
    for (int j = 0; j < 2; ++j) {
      // g[i, j] is element (i + 2 j) of the first-index-fastest order.
      const size_t e = (size_t)(4 * (i + 2 * j));
      char buf[200];
      std::snprintf(
          buf, sizeof buf, "%s{\"1\": %.17g, \"2\": [%.17g, %.17g, %.17g]}",
          j ? ", " : "", theta[e], theta[e + 1], theta[e + 2], theta[e + 3]);
      json += buf;
    }
    json += "]";
  }
  json += "], \"n\": [";
  for (int i = 0; i < 2; ++i) {
    const size_t e = 16 + (size_t)i * 11;
    char buf[600];
    std::snprintf(
        buf, sizeof buf,
        "%s{\"1\": %.17g, \"2\": [{\"1\": %.17g, \"2\": [[%.17g, %.17g], "
        "[%.17g, %.17g]]}, {\"1\": %.17g, \"2\": [[%.17g, %.17g], [%.17g, "
        "%.17g]]}]}",
        i ? ", " : "", theta[e], theta[e + 1], theta[e + 2], theta[e + 4],
        theta[e + 3], theta[e + 5], theta[e + 6], theta[e + 7], theta[e + 9],
        theta[e + 8], theta[e + 10]);
    json += buf;
  }
  json += "]}";
  std::vector<double> from_json(q.size());
  ok = bs_param_unconstrain_json(m, json.c_str(), from_json.data(), &err) == 0;
  expect_true(std::string("tuple array unconstrain json: ") + (err ? err : ""),
              ok);
  bs_free_error_msg(err);
  err = nullptr;
  for (size_t i = 0; ok && i < q.size(); ++i)
    expect_near("tuple array json q[" + std::to_string(i) + "]", from_json[i],
                want_json[i]);
  // The log density's own columns, element by element as CmdStan's: the
  // constrained names and variables a stanli_model reports, and one free
  // block per declared parameter.
  char model_err[4096] = "";
  stanli_model* sm = stanli_model_new_with_opts(
      c.mir.c_str(), "{\"K\": 2}", nullptr, model_err, sizeof model_err);
  expect_true(std::string("tuple array stanli_model: ") + model_err,
              sm != nullptr);
  if (sm != nullptr) {
    std::string names;
    for (int64_t i = 0; i < stanli_n_constrained(sm); ++i)
      names += (i ? "," : "") + std::string(stanli_constrained_name(sm, i));
    expect_eq("tuple array constrained names", names,
              "g.1.1:1,g.1.1:2.1,g.1.1:2.2,g.1.1:2.3,g.2.1:1,g.2.1:2.1,g.2."
              "1:2.2,g.2.1:2.3,g.1.2:1,g.1.2:2.1,g.1.2:2.2,g.1.2:2.3,g.2.2:"
              "1,g.2.2:2.1,g.2.2:2.2,g.2.2:2.3,n.1:1,n.1:2.1:1,n.1:2.1:2.1."
              "1,n.1:2.1:2.2.1,n.1:2.1:2.1.2,n.1:2.1:2.2.2,n.1:2.2:1,n.1:2."
              "2:2.1.1,n.1:2.2:2.2.1,n.1:2.2:2.1.2,n.1:2.2:2.2.2,n.2:1,n.2:"
              "2.1:1,n.2:2.1:2.1.1,n.2:2.1:2.2.1,n.2:2.1:2.1.2,n.2:2.1:2.2."
              "2,n.2:2.2:1,n.2:2.2:2.1.1,n.2:2.2:2.2.1,n.2:2.2:2.1.2,n.2:2."
              "2:2.2.2");
    const auto variables = [&](int set) {
      std::string out;
      for (int64_t i = 0; i < stanli_n_variables(sm, set); ++i) {
        out += std::string(i ? "," : "") + stanli_variable_name(sm, set, i);
        for (int64_t k = 0; k < stanli_variable_n_dims(sm, set, i); ++k)
          out += ":" + std::to_string(stanli_variable_dim(sm, set, i, k));
      }
      return out;
    };
    const std::string constrained = variables(STANLI_CONSTRAINED_COLUMNS);
    const std::string written = variables(STANLI_WRITE_ARRAY_COLUMNS);
    expect_true(
        "tuple array constrained variables are the parameters of "
        "write_array's: " +
            constrained + " vs " + written,
        !constrained.empty() &&
            written.compare(0, constrained.size() + 1, constrained + ",") == 0);
    expect_true("tuple array parameter blocks",
                stanli_n_param_blocks(sm) == 2 &&
                    std::string(stanli_param_block_name(sm, 0)) == "g" &&
                    stanli_param_block_size(sm, 0) == 12 &&
                    std::string(stanli_param_block_name(sm, 1)) == "n" &&
                    stanli_param_block_size(sm, 1) == 10);
    stanli_model_free(sm);
  }
  bs_model_destruct(m);
}

void test_named_source_and_warnings() {
  Compilation empty = compile("", "dir/empty.stan");
  if (!stanli_has_embedded_stanc()) {
    expect_true("no embedded stanc is reported",
                !empty.ok && !empty.error.empty());
    return;
  }
  expect_true("empty model compiles: " + empty.error, empty.ok);
  expect_true("an empty model has one warning", empty.messages.size() == 1);
  if (empty.messages.size() == 1) {
    expect_true("the warning is a compiler warning",
                empty.messages[0].first == STANLI_COMPILER_WARNING);
    expect_true("the warning says so",
                empty.messages[0].second.find("Empty model detected") !=
                    std::string::npos);
    expect_true(
        "the warning names the file",
        empty.messages[0].second.find("dir/empty.stan") != std::string::npos);
  }

  Compilation clean = compile("model {}", nullptr);
  expect_true("a clean model has no messages",
              clean.ok && clean.messages.empty());

  const char* broken = "parameters { real x }\nmodel { x ~ normal(0, 1); }\n";
  Compilation bad = compile(broken, "dir/broken.stan");
  expect_true("a syntax error is reported", !bad.ok && bad.mir.empty());
  expect_true("the error names the file: " + bad.error,
              bad.error.find("dir/broken.stan") != std::string::npos &&
                  bad.error.find("'string'") == std::string::npos);

  char err[8192]{};
  stanli_model_opts defaults;
  stanli_model_opts_init(&defaults);
  stanli_model* model = abi9_model_new_from_stan_named(
      "", "dir/empty.stan", "{}", &defaults, err, sizeof err);
  expect_true(std::string("named empty model builds: ") + err,
              model != nullptr);
  if (model) {
    expect_true("model keeps the compiler warning",
                stanli_model_n_compiler_messages(model) == 1 &&
                    stanli_model_compiler_message_kind(model, 0) ==
                        STANLI_COMPILER_WARNING &&
                    std::strstr(stanli_model_compiler_message(model, 0),
                                "dir/empty.stan") != nullptr);
    stanli_model_free(model);
  }
  model = abi9_model_new_from_stan_named(broken, "dir/broken.stan", "{}",
                                         &defaults, err, sizeof err);
  expect_true(
      "named build reports syntax errors",
      model == nullptr && std::strstr(err, "dir/broken.stan") != nullptr);
}

const char* kAnnotatedHierarchy =
    "data { int<lower=1> J; vector[J] y; }\n"
    "parameters {\n"
    "  @latent vector[J] a;\n"
    "  real mu;\n"
    "  real<lower=0> sigma;\n"
    "}\n"
    "model { a ~ normal(mu, sigma); y ~ normal(a, 1); }\n";

std::string without_annotations(std::string code) {
  const std::string tag = "@latent ";
  for (size_t at = code.find(tag); at != std::string::npos; at = code.find(tag))
    code.erase(at, tag.size());
  return code;
}

void test_declaration_annotations() {
  if (!stanli_has_embedded_stanc()) return;
  const std::string annotated = kAnnotatedHierarchy;
  const std::string plain = without_annotations(annotated);
  expect_true("the plain copy has no annotation",
              plain.find('@') == std::string::npos);

  Compilation known = compile(annotated, "latent.stan");
  expect_true("@latent compiles: " + known.error, known.ok);
  expect_true("@latent does not warn", known.messages.empty());

  std::string with_foo = annotated;
  with_foo.replace(with_foo.find("  real mu;"), 10, "  @foo real mu;");
  Compilation foo = compile(with_foo, "foo.stan");
  expect_true("@foo compiles: " + foo.error, foo.ok);
  expect_true("@foo warns once", foo.messages.size() == 1);
  if (foo.messages.size() == 1) {
    expect_true("the warning is a compiler warning",
                foo.messages[0].first == STANLI_COMPILER_WARNING);
    expect_true("the warning names the annotation: " + foo.messages[0].second,
                foo.messages[0].second.find("Unknown annotation '@foo'") !=
                    std::string::npos);
  }

  const char* data = "{\"J\":3,\"y\":[0.4,-1.2,2.5]}";
  char err[8192]{};
  stanli_model* a = abi9_model_new_from_stan(annotated.c_str(), data, nullptr,
                                             err, sizeof err);
  expect_true(std::string("annotated model builds: ") + err, a != nullptr);
  stanli_model* b =
      abi9_model_new_from_stan(plain.c_str(), data, nullptr, err, sizeof err);
  expect_true(std::string("plain model builds: ") + err, b != nullptr);
  if (a && b) {
    expect_true(
        "both models have five unconstrained parameters",
        stanli_n_unconstrained(a) == 5 && stanli_n_unconstrained(b) == 5);
    const double q[5] = {0.3, -0.7, 1.1, 0.2, -0.4};
    double lp_a = 0, lp_b = 0, g_a[5]{}, g_b[5]{};
    expect_true("annotated gradient", abi9_grad(a, q, &lp_a, g_a) == 0);
    expect_true("plain gradient", abi9_grad(b, q, &lp_b, g_b) == 0);
    expect_true("annotations leave the log density bitwise equal",
                lp_a == lp_b);
    for (int i = 0; i < 5; ++i)
      expect_true("annotations leave the gradient bitwise equal",
                  g_a[i] == g_b[i]);
    const int set = STANLI_CONSTRAINED_COLUMNS;
    expect_true("variable a is first",
                std::string(stanli_variable_name(a, set, 0)) == "a");
    expect_true("a has one annotation",
                stanli_variable_n_annotations(a, set, 0) == 1);
    const char* note = stanli_variable_annotation(a, set, 0, 0);
    expect_true("a is annotated latent",
                note != nullptr && std::string(note) == "latent");
    expect_true("no annotation past the end",
                stanli_variable_annotation(a, set, 0, 1) == nullptr);
    expect_true("mu is unannotated",
                stanli_variable_n_annotations(a, set, 1) == 0);
    expect_true("out-of-range variable has no annotations",
                stanli_variable_n_annotations(a, set, 9) == 0);
    for (int64_t i = 0; i < stanli_n_variables(b, set); ++i)
      expect_true("plain model has no annotations",
                  stanli_variable_n_annotations(b, set, i) == 0);
  }
  stanli_model_free(a);
  stanli_model_free(b);
}

void test_variables_and_layouts() {
  const std::string mir = slurp("tests/fixtures/amatwa.mir");
  char err[8192]{};
  stanli_model* m = stanli_model_new_with_opts(
      mir.c_str(), slurp("tests/fixtures/amatwa.json").c_str(), nullptr, err,
      sizeof err);
  expect_true(std::string("amatwa builds: ") + err, m != nullptr);
  if (m != nullptr) {
    expect_true("one constrained variable",
                stanli_n_variables(m, STANLI_CONSTRAINED_COLUMNS) == 1);
    expect_eq("its name",
              stanli_variable_name(m, STANLI_CONSTRAINED_COLUMNS, 0), "m");
    std::vector<int64_t> dims;
    for (int64_t k = 0;
         k < stanli_variable_n_dims(m, STANLI_CONSTRAINED_COLUMNS, 0); ++k)
      dims.push_back(stanli_variable_dim(m, STANLI_CONSTRAINED_COLUMNS, 0, k));
    expect_true("its dims are array then matrix",
                dims == std::vector<int64_t>({2, 2, 3}));
    expect_true("an unknown set has no variables",
                stanli_n_variables(m, 7) == 0 &&
                    stanli_variable_name(m, 7, 0) == nullptr);
    stanli_model_free(m);
  }

  bool seen_resume_out = false, sizes_agree = true;
  const stanli_field_layout* fields = stanli_field_layouts();
  for (int64_t i = 0; i < stanli_n_field_layouts(); ++i) {
    const std::string type = fields[i].type, field = fields[i].field;
    if (type == "stanli_sample_opts" && field == "resume_out")
      seen_resume_out =
          fields[i].offset == offsetof(stanli_sample_opts, resume_out) &&
          fields[i].size == sizeof(void*);
    if (type == "stanli_sample_opts")
      sizes_agree =
          sizes_agree && fields[i].type_size == sizeof(stanli_sample_opts);
  }
  expect_true("the layout table describes stanli_sample_opts",
              seen_resume_out && sizes_agree);

  expect_true(
      "summary stat names follow the enum",
      stanli_n_summary_stats() == STANLI_N_SUMMARY_STATS &&
          std::string(stanli_summary_stat_name(STANLI_STAT_RHAT)) == "r_hat" &&
          std::string(stanli_summary_stat_name(STANLI_STAT_Q50)) == "q50" &&
          stanli_summary_stat_name(STANLI_N_SUMMARY_STATS) == nullptr);
  expect_true("sampler column count",
              stanli_n_sampler_columns() == STANLI_N_SAMPLER_COLS);
}

// A run that cannot start says so with -1, distinct from a count of failed
// chains.
void test_sample_setup_error() {
  const std::string mir = slurp("tests/fixtures/conj.mir");
  char err[8192]{};
  stanli_model* m = stanli_model_new_with_opts(
      mir.c_str(), slurp("tests/fixtures/conj.json").c_str(), nullptr, err,
      sizeof err);
  if (m == nullptr) {
    expect_true(std::string("conj builds: ") + err, false);
    return;
  }
  stanli_sample_opts opts;
  stanli_sample_opts_init(&opts);
  opts.chains = 1;
  std::vector<double> draws(1);
  expect_true(
      "negative refresh is a setup error",
      abi9_sample_multi_metric(m, &opts, nullptr, -1, draws.data(), nullptr,
                               nullptr, nullptr, nullptr, nullptr, nullptr,
                               nullptr, nullptr, err, sizeof err) == -1);
  expect_true(
      "null options are a setup error",
      abi9_sample_multi_metric(m, nullptr, nullptr, 0, draws.data(), nullptr,
                               nullptr, nullptr, nullptr, nullptr, nullptr,
                               nullptr, nullptr, err, sizeof err) == -1);
  stanli_model_free(m);
}

// stanli_grad_err says why an evaluation failed: Stan's own message, and
// whether the model rejected the point or could not be evaluated there.
void test_grad_messages() {
  stanli_model* m = from_stan(
      "parameters { real x; }\n"
      "model {\n"
      "  array[2] real a = {1.0, 2.0};\n"
      "  int i = 1;\n"
      "  if (x < -1) i = 3;\n"
      "  if (x > 1) reject(\"x is too big: \", x);\n"
      "  target += a[i];\n"
      "  x ~ normal(0, 1);\n"
      "}\n");
  if (m == nullptr) return;
  double lp = 0, grad = 0;
  char err[512] = "untouched";
  double x = 0.5;
  expect_true(
      "grad_err succeeds inside the support",
      abi9_grad_err(m, &x, &lp, &grad, err, sizeof err) == STANLI_EVAL_OK &&
          std::string(err) == "untouched" && grad == -0.5);
  x = 2.0;
  int rc = abi9_grad_err(m, &x, &lp, nullptr, err, sizeof err);
  expect_true(
      std::string("grad_err reports a reject: ") + err,
      rc == STANLI_EVAL_REJECTED &&
          std::string(err).find("x is too big: 2") != std::string::npos &&
          lp == -std::numeric_limits<double>::infinity());
  x = -2.0;
  rc = abi9_grad_err(m, &x, &lp, &grad, err, sizeof err);
  expect_true(std::string("grad_err reports an index out of range: ") + err,
              rc == STANLI_EVAL_FAILED &&
                  std::string(err).find("index") != std::string::npos);
  expect_true("stanli_grad returns STANLI_EVAL_FAILED",
              abi9_grad(m, &x, &lp, &grad) == STANLI_EVAL_FAILED);
  stanli_model_free(m);

  // Initialization retries only REJECTED points, so the checks that guard
  // a model's support must all be domain errors, as in Stan.
  const char* support[] = {
      "parameters { real x; }\n"
      "transformed parameters { real<lower=0> t = x; }\n"
      "model { x ~ normal(0, 1); }\n",
      "parameters { real x; } model { 1 ~ normal(0, x); }\n",
      "parameters { real x; }\n"
      "model { matrix[2, 2] S = [[1, x], [x, 1]];\n"
      "  target += multi_normal_lpdf([0, 0]' | [0, 0]', S); }\n",
      "parameters { real x; }\n"
      "model { matrix[2, 2] S = [[1, x], [x, 1]];\n"
      "  target += sum(cholesky_decompose(S)); }\n",
      "parameters { real x; } model { target += lgamma(x) + log(x); }\n"};
  for (const char* code : support) {
    stanli_model* s = from_stan(code);
    if (s == nullptr) continue;
    x = -2.0;
    const int status = abi9_grad_err(s, &x, &lp, &grad, err, sizeof err);
    expect_true(
        std::string("a support check is a rejection: ") + err + "\n" + code,
        status == STANLI_EVAL_REJECTED ||
            (status == STANLI_EVAL_OK && !std::isfinite(lp)));
    stanli_model_free(s);
  }
}

// stanli_log_prob_batch gives each point the bits of stanli_grad_err
// without a gradient, the same status, and the lowest-numbered failure's
// message, whatever the number of threads.
void test_log_prob_batch() {
  stanli_model* m = from_stan(
      "parameters { real<lower=0> s; real x; }\n"
      "model {\n"
      "  array[2] real a = {1.0, 2.0};\n"
      "  int i = 1;\n"
      "  if (x < -1) i = 3;\n"
      "  if (x > 1) reject(\"x is too big: \", x);\n"
      "  target += a[i];\n"
      "  x ~ normal(0, 1);\n"
      "  s ~ exponential(1);\n"
      "}\n");
  if (m == nullptr) return;
  const int64_t n = stanli_n_unconstrained(m);
  const int64_t kDraws = 64;
  // x in (-1, 1) except point 9, which rejects, and point 17, which reads
  // out of range.
  std::vector<double> q((size_t)(kDraws * n));
  for (int64_t d = 0; d < kDraws; ++d) {
    q[(size_t)(d * n)] = -1.5 + 0.05 * (double)d;
    q[(size_t)(d * n + 1)] = -0.9 + 0.025 * (double)d;
  }
  q[(size_t)(9 * n + 1)] = 1.5;
  q[(size_t)(17 * n + 1)] = -1.5;
  std::vector<double> want_lp((size_t)kDraws);
  std::vector<int> want_status((size_t)kDraws);
  char err[512];
  for (int64_t d = 0; d < kDraws; ++d)
    want_status[(size_t)d] = abi9_grad_err(
        m, &q[(size_t)(d * n)], &want_lp[(size_t)d], nullptr, err, sizeof err);
  expect_true("the batch test has a rejected and a failed point",
              want_status[9] == STANLI_EVAL_REJECTED &&
                  want_status[17] == STANLI_EVAL_FAILED);

  for (int threads : {-3, 0, 1, 2, 4, 7, 64, 1000}) {
    for (int rep = 0; rep < (threads > 1 ? 10 : 1); ++rep) {
      std::vector<double> lp((size_t)kDraws, 12345.0);
      std::vector<int> status((size_t)kDraws, -7);
      std::snprintf(err, sizeof err, "untouched");
      const int rc =
          stanli_log_prob_batch(m, q.data(), kDraws, 1, threads, lp.data(),
                                status.data(), err, sizeof err);
      const std::string label =
          "log_prob_batch on " + std::to_string(threads) + " threads";
      expect_true(
          label + " returns the lowest failure: " + err,
          rc == STANLI_EVAL_REJECTED &&
              std::string(err).find("x is too big: 1.5") != std::string::npos);
      expect_true(label + " matches grad_err bit for bit",
                  std::memcmp(lp.data(), want_lp.data(),
                              sizeof(double) * (size_t)kDraws) == 0);
      expect_true(label + " gives each point its status",
                  status == want_status);
    }
  }

  // The lowest-numbered failure wins even when a later one is a different
  // kind, and a null status array is allowed.
  {
    std::vector<double> q2(q.begin() + 10 * n, q.end());
    std::vector<double> lp((size_t)(kDraws - 10));
    const int rc = stanli_log_prob_batch(m, q2.data(), kDraws - 10, 1, 4,
                                         lp.data(), nullptr, err, sizeof err);
    expect_true(std::string("log_prob_batch reports point 7's failure: ") + err,
                rc == STANLI_EVAL_FAILED &&
                    std::string(err).find("index") != std::string::npos &&
                    lp[7] == -std::numeric_limits<double>::infinity() &&
                    lp[0] == want_lp[10]);
  }

  // Every point inside the support: OK, and err is left alone.
  {
    std::vector<double> lp(8);
    std::vector<int> status(8, -7);
    std::snprintf(err, sizeof err, "untouched");
    const int rc = stanli_log_prob_batch(m, q.data(), 8, 1, 4, lp.data(),
                                         status.data(), err, sizeof err);
    expect_true(
        "log_prob_batch succeeds inside the support",
        rc == STANLI_EVAL_OK && std::string(err) == "untouched" &&
            std::memcmp(lp.data(), want_lp.data(), 8 * sizeof(double)) == 0 &&
            std::vector<int>(8, STANLI_EVAL_OK) == status);
  }

  // One point is stanli_grad_err itself.
  {
    double lp = 0;
    int status = -7;
    const int rc = stanli_log_prob_batch(m, &q[(size_t)(3 * n)], 1, 1, 4, &lp,
                                         &status, err, sizeof err);
    expect_true("log_prob_batch of one point",
                rc == STANLI_EVAL_OK && status == STANLI_EVAL_OK &&
                    std::memcmp(&lp, &want_lp[3], sizeof lp) == 0);
  }

  // Without the Jacobian the density drops log|ds/du| = u for s = exp(u).
  // The second call reuses the program that the first one compiled.
  for (int threads : {1, 4}) {
    std::vector<double> lp((size_t)kDraws);
    std::vector<int> status((size_t)kDraws);
    stanli_log_prob_batch(m, q.data(), kDraws, 0, threads, lp.data(),
                          status.data(), err, sizeof err);
    expect_true("log_prob_batch without the Jacobian keeps the statuses",
                status == want_status);
    for (int64_t d = 0; d < kDraws; ++d)
      if (want_status[(size_t)d] == STANLI_EVAL_OK)
        expect_near(
            "log_prob_batch without the Jacobian at point " + std::to_string(d),
            lp[(size_t)d] + q[(size_t)(d * n)], want_lp[(size_t)d]);
  }

  // No points: OK, and nothing is read or written.
  std::snprintf(err, sizeof err, "untouched");
  expect_true("log_prob_batch of no points",
              stanli_log_prob_batch(m, nullptr, 0, 1, 4, nullptr, nullptr, err,
                                    sizeof err) == STANLI_EVAL_OK &&
                  std::string(err) == "untouched");

  // Arguments it cannot use fail before writing anything.
  {
    double lp[2] = {7.0, 7.0};
    int status[2] = {-7, -7};
    const auto untouched = [&] {
      return lp[0] == 7.0 && lp[1] == 7.0 && status[0] == -7 && status[1] == -7;
    };
    err[0] = '\0';
    expect_true("log_prob_batch refuses a null model",
                stanli_log_prob_batch(nullptr, q.data(), 2, 1, 1, lp, status,
                                      err, sizeof err) == STANLI_EVAL_FAILED &&
                    std::string(err).find("null model") != std::string::npos &&
                    untouched());
    err[0] = '\0';
    expect_true("log_prob_batch refuses a negative count",
                stanli_log_prob_batch(m, q.data(), -1, 1, 1, lp, status, err,
                                      sizeof err) == STANLI_EVAL_FAILED &&
                    std::string(err).find("negative") != std::string::npos &&
                    untouched());
    err[0] = '\0';
    expect_true("log_prob_batch refuses a null lp",
                stanli_log_prob_batch(m, q.data(), 2, 1, 1, nullptr, status,
                                      err, sizeof err) == STANLI_EVAL_FAILED &&
                    std::string(err).find("null lp") != std::string::npos &&
                    untouched());
    err[0] = '\0';
    expect_true(
        "log_prob_batch refuses null points",
        stanli_log_prob_batch(m, nullptr, 2, 1, 1, lp, status, err,
                              sizeof err) == STANLI_EVAL_FAILED &&
            std::string(err).find("null parameter") != std::string::npos &&
            untouched());
  }

  // Counts whose buffers could not exist fail before any buffer is touched.
  // lp and status hold two elements, so a write past them is a bug that
  // ASan reports. The second count fits by itself but n_draws * n does not.
  {
    double lp[2] = {7.0, 7.0};
    int status[2] = {-7, -7};
    const int64_t too_many_points =
        (int64_t)(std::min<uint64_t>(SIZE_MAX, PTRDIFF_MAX) / sizeof(double) /
                  (uint64_t)n) +
        1;
    for (int64_t count : {INT64_MAX, too_many_points}) {
      err[0] = '\0';
      expect_true(
          "log_prob_batch refuses n_draws = " + std::to_string(count),
          stanli_log_prob_batch(m, q.data(), count, 1, 4, lp, status, err,
                                sizeof err) == STANLI_EVAL_FAILED &&
              std::string(err).find("too large") != std::string::npos &&
              lp[0] == 7.0 && lp[1] == 7.0 && status[0] == -7 &&
              status[1] == -7);
    }
  }

  // When copying a point's error message runs out of memory, that point
  // still gets -inf and a failing status, and the call does not report OK.
  // Point 9 rejects with a long message, and allocations of the sizes that
  // libc++ and libstdc++ request to copy it fail.
  if (stanli_has_embedded_stanc()) {
    const std::string tail(733, 'z');
    const std::string code =
        "parameters { real x; }\n"
        "model {\n"
        "  if (x > 1) reject(\"" +
        tail +
        "\");\n"
        "  x ~ normal(0, 1);\n"
        "}\n";
    stanli_model* long_reject = from_stan(code.c_str());
    if (long_reject != nullptr) {
      std::vector<double> pts(16);
      for (size_t d = 0; d < pts.size(); ++d) pts[d] = -0.5 + 0.05 * (double)d;
      pts[9] = 1.5;
      std::string want_err;
      {
        double one_lp = 0;
        char one_err[1024];
        abi9_grad_err(long_reject, &pts[9], &one_lp, nullptr, one_err,
                      sizeof one_err);
        want_err = one_err;
      }
      // Count the requests of the message's size that one batch makes; the
      // last of them is the copy into the batch's failure record.
      // libstdc++ asks for length + 1 bytes; libc++ rounds that up to a
      // multiple of 16.
      const auto run = [&](int threads, int64_t fail_at,
                           std::vector<double>& lp, std::vector<int>& status) {
        g_watch_only_caller.store(threads == 1, std::memory_order_release);
        g_watched_allocs = 0;
        g_fail_at = fail_at;
        g_watch_size_a = want_err.size() + 1;
        g_watch_size_b = (want_err.size() + 1 + 15) / 16 * 16;
        const int rc = stanli_log_prob_batch(
            long_reject, pts.data(), (int64_t)pts.size(), 1, threads, lp.data(),
            status.data(), err, sizeof err);
        g_watch_size_a = 0;
        g_watch_size_b = 0;
        g_fail_at = 0;
        g_watch_only_caller.store(false, std::memory_order_release);
        return rc;
      };
      // Other threads (a background compile, say) can make requests of the
      // same size or attach JIT mid-sweep, so the count can vary between
      // calls. Fail each request in turn: whichever one fails, every point is
      // written and point 9 fails, and failing the copy gives the fixed
      // message. Retry once if JIT attachment shifted the count mid-sweep.
      g_watch_caller_tid = std::this_thread::get_id();
      for (int threads : {1, 4}) {
        std::vector<double> lp(pts.size());
        std::vector<int> status(pts.size());
        const std::string label = "log_prob_batch on " +
                                  std::to_string(threads) +
                                  " threads when a message cannot be copied";
        bool all_written = true;
        bool saw_fixed = false;
        int64_t requests = 0;
        for (int attempt = 0; attempt < 2 && !saw_fixed; ++attempt) {
          run(threads, 0, lp, status);
          run(threads, 0, lp, status);
          requests = g_watched_allocs.load();
          for (int64_t k = 1; k <= requests + 4; ++k) {
            std::fill(lp.begin(), lp.end(), 12345.0);
            std::fill(status.begin(), status.end(), -7);
            std::snprintf(err, sizeof err, "untouched");
            const int rc = run(threads, k, lp, status);
            bool written = rc != STANLI_EVAL_OK &&
                           status[9] != STANLI_EVAL_OK &&
                           lp[9] == -std::numeric_limits<double>::infinity() &&
                           std::string(err) != "untouched" && err[0] != '\0';
            for (size_t d = 0; d < pts.size(); ++d)
              written = written && status[d] != -7 && lp[d] != 12345.0 &&
                        (status[d] == STANLI_EVAL_OK) == std::isfinite(lp[d]);
            if (!written)
              std::printf(
                  "  failing request %lld of %lld left a point "
                  "unwritten or OK: %s\n",
                  (long long)k, (long long)requests, err);
            all_written = all_written && written;
            saw_fixed =
                saw_fixed ||
                std::string(err).find("could not record") != std::string::npos;
          }
          if (requests == 0) break;
        }
        expect_true(label + " writes every point", all_written);
        // The replacement operator new reaches the library only when both
        // share one C++ runtime: not on Windows, nor on Linux, where the
        // library links libstdc++ statically.
        if (requests > 0)
          expect_true(label + " reports the fixed message", saw_fixed);
      }
      stanli_model_free(long_reject);
    }
  }
  stanli_model_free(m);

  // A model without parameters needs no points.
  if (stanli_model* empty = from_stan("model { }\n")) {
    double lp[3] = {7, 7, 7};
    expect_true("log_prob_batch of a model without parameters",
                stanli_log_prob_batch(empty, nullptr, 3, 1, 2, lp, nullptr, err,
                                      sizeof err) == STANLI_EVAL_OK &&
                    lp[0] == 0 && lp[1] == 0 && lp[2] == 0);
    stanli_model_free(empty);
  }

  // A model whose reduce_sum runs on a team: every copy gets a team of its
  // own, and the answers still match one thread's.
  if (stanli_has_embedded_stanc()) {
    const char* code = R"(
      functions {
        real psum(array[] real y, int start, int end, real mu, real sigma) {
          return normal_lpdf(y | mu, sigma);
        }
      }
      data { int<lower=1> N; array[N] real y; }
      parameters { real mu; real<lower=0> sigma; }
      model {
        mu ~ std_normal();
        sigma ~ exponential(1);
        target += reduce_sum(psum, y, 1000, mu, sigma);
      }
    )";
    // Long enough that the reduce_sum runs on a team rather than falling
    // back to one thread.
    std::string data = "{\"N\":100000,\"y\":[";
    for (int i = 0; i < 100000; ++i)
      data += (i ? "," : "") + std::to_string(0.1 * (i % 9) - 0.3);
    data += "]}";
    stanli_model_opts mopts;
    stanli_model_opts_init(&mopts);
    mopts.threads_per_chain = stanli_thread_safe() ? 2 : 1;
    char build_err[8192]{};
    stanli_model* rs = abi9_model_new_from_stan(code, data.c_str(), &mopts,
                                                build_err, sizeof build_err);
    expect_true(std::string("reduce_sum batch model builds: ") + build_err,
                rs != nullptr);
    if (rs != nullptr) {
      expect_true(
          "the batch reduce_sum model runs on a team",
          stanli_reduce_sum_count(rs) == (stanli_thread_safe() ? 1 : 0));
      const int64_t k = 48;
      std::vector<double> pts((size_t)(2 * k));
      for (int64_t d = 0; d < k; ++d) {
        pts[(size_t)(2 * d)] = -1 + 0.04 * (double)d;
        pts[(size_t)(2 * d + 1)] = -0.5 + 0.02 * (double)d;
      }
      std::vector<double> want((size_t)k), got((size_t)k);
      for (int64_t d = 0; d < k; ++d)
        abi9_grad_err(rs, &pts[(size_t)(2 * d)], &want[(size_t)d], nullptr, err,
                      sizeof err);
      const int rc = stanli_log_prob_batch(rs, pts.data(), k, 1, 4, got.data(),
                                           nullptr, err, sizeof err);
      expect_true(
          "log_prob_batch with reduce_sum teams matches grad_err",
          rc == STANLI_EVAL_OK && std::memcmp(got.data(), want.data(),
                                              sizeof(double) * (size_t)k) == 0);
      stanli_model_free(rs);
    }
  }
}

// A zero-size local takes the size of its first assignment. stanli gives it
// one size when it compiles the model, so when a branch on a parameter makes
// that assignment and does not run, a later read is an error that stops
// the evaluation. Where the assignment ran, the values are CmdStan's
// (log_prob method, jacobian=1).
void test_branch_sized_locals() {
  struct Case {
    const char* name;
    const char* body;
    double lp_pos, grad_pos;  // CmdStan at mu = 0.5
    // CmdStan at mu = -0.5; unset when stanli reports the local instead.
    // In a function, the message names the local that stanc's inlining
    // made of v.
    bool neg_ok;
    double lp_neg, grad_neg;
  };
  const Case cases[] = {
      {"vector",
       "model {\n  vector[0] v;\n  if (mu > 0) v = rep_vector(mu, 3);\n"
       "  mu ~ normal(0, 1);\n  target += sum(v);\n}\n",
       1.375, 2.5, false, 0, 0},
      {"matrix",
       "model {\n  matrix[0, 0] v;\n  if (mu > 0) v = rep_matrix(mu, 2, 3);\n"
       "  mu ~ normal(0, 1);\n  target += sum(v);\n}\n",
       2.875, 5.5, false, 0, 0},
      {"row_vector",
       "model {\n  row_vector[0] v;\n"
       "  if (mu > 0) v = rep_row_vector(mu, 3);\n"
       "  mu ~ normal(0, 1);\n  target += sum(v);\n}\n",
       1.375, 2.5, false, 0, 0},
      {"array",
       "model {\n  array[0] real v;\n  if (mu > 0) v = {mu, 2 * mu};\n"
       "  mu ~ normal(0, 1);\n  target += sum(v);\n}\n",
       1.375, 2.5, false, 0, 0},
      {"nested branch",
       "model {\n  vector[0] v;\n  if (mu > -10) {\n"
       "    if (mu > 0) v = rep_vector(mu, 2);\n  }\n"
       "  mu ~ normal(0, 1);\n  target += sum(v);\n}\n",
       0.875, 1.5, false, 0, 0},
      {"for loop",
       "model {\n  vector[0] v;\n  for (k in 1:2) {\n"
       "    if (mu > 0) v = rep_vector(k * mu, 2);\n  }\n"
       "  mu ~ normal(0, 1);\n  target += sum(v);\n}\n",
       1.875, 3.5, false, 0, 0},
      {"while loop",
       "model {\n  real total = 0;\n  real k = 0;\n  while (k < 2 + mu) {\n"
       "    vector[0] v;\n    if (mu > 0) v = rep_vector(mu, 2);\n"
       "    total += sum(v);\n    k += 1;\n  }\n"
       "  mu ~ normal(0, 1);\n  target += total;\n}\n",
       2.875, 5.5, false, 0, 0},
      {"function", "model { mu ~ normal(0, 1); target += f(mu); }\n", 1.375,
       2.5, false, 0, 0},
      {"size",
       "model {\n  vector[0] v;\n  if (mu > 0) v = rep_vector(mu, 3);\n"
       "  mu ~ normal(0, 1);\n  target += size(v);\n}\n",
       2.875, -0.5, false, 0, 0},
      // CmdStan raises an index error here; stanli names the local.
      {"element write",
       "model {\n  vector[0] v;\n  if (mu > 0) v = rep_vector(mu, 3);\n"
       "  v[1] = 2 * mu;\n  mu ~ normal(0, 1);\n  target += sum(v);\n}\n",
       1.875, 3.5, false, 0, 0},
      // Read only where the assignment ran: valid on both sides.
      {"read inside the branch",
       "model {\n  vector[0] v;\n  if (mu > 0) v = rep_vector(mu, 3);\n"
       "  mu ~ normal(0, 1);\n  if (mu > 0) target += sum(v);\n}\n",
       1.375, 2.5, true, -0.125, 0.5},
      {"both arms assign",
       "model {\n  vector[0] v;\n"
       "  if (mu > 0) v = rep_vector(mu, 3); else v = rep_vector(-mu, 3);\n"
       "  mu ~ normal(0, 1);\n  target += sum(v);\n}\n",
       1.375, 2.5, true, 1.375, -2.5},
      // An earlier branch sizes v, so the second region gets v's status
      // from the first; both of its arms assign v.
      {"both arms assign after an earlier branch",
       "model {\n  vector[0] v;\n  if (mu > 1) v = rep_vector(mu, 3);\n"
       "  if (mu > 0) v = rep_vector(1, 3); else v = rep_vector(2, 3);\n"
       "  mu ~ normal(0, 1);\n  target += sum(v);\n}\n",
       2.875, -0.5, true, 5.875, 0.5},
  };
  for (const Case& c : cases) {
    const std::string code =
        std::string(
            "functions {\n  real f(real mu) {\n    vector[0] v;\n"
            "    if (mu > 0) v = rep_vector(mu, 3);\n"
            "    return sum(v);\n  }\n}\n"
            "parameters { real mu; }\n") +
        c.body;
    stanli_model* m = from_stan(code.c_str());
    if (m == nullptr) continue;
    double lp = 0, grad = 0;
    char err[512]{};
    double mu = 0.5;
    int rc = abi9_grad_err(m, &mu, &lp, &grad, err, sizeof err);
    expect_true(std::string(c.name) + ": assigned path evaluates: " + err,
                rc == STANLI_EVAL_OK);
    expect_near(std::string(c.name) + ": lp where the branch ran", lp,
                c.lp_pos);
    expect_near(std::string(c.name) + ": gradient where the branch ran", grad,
                c.grad_pos);
    mu = -0.5;
    err[0] = '\0';
    rc = abi9_grad_err(m, &mu, &lp, &grad, err, sizeof err);
    if (c.neg_ok) {
      expect_true(std::string(c.name) + ": other path evaluates: " + err,
                  rc == STANLI_EVAL_OK);
      expect_near(std::string(c.name) + ": lp where the branch did not run", lp,
                  c.lp_neg);
      expect_near(
          std::string(c.name) + ": gradient where the branch did not run", grad,
          c.grad_neg);
    } else {
      const std::string message(err);
      expect_true(
          std::string(c.name) +
              ": an unassigned read stops the evaluation: " + message,
          rc == STANLI_EVAL_FAILED &&
              message.find(" was not assigned on this path") !=
                  std::string::npos &&
              (std::string(c.name) == "function" ||
               message.find(": v was not assigned") != std::string::npos) &&
              message.find("stanli does not support a local whose size "
                           "depends on") != std::string::npos);
    }
    stanli_model_free(m);
  }

  // The statement after the read at the top of the loop gives v three
  // elements, so stanli compiles v with three elements and the first trip
  // reads it unassigned. CmdStan gives lp 4.375 at mu = 0.5; stanli
  // reports v.
  stanli_model* m = from_stan(
      "parameters { real mu; }\n"
      "model {\n  vector[0] v;\n  real acc = 0;\n  real k = 0;\n"
      "  while (k < mu + 3) {\n    acc += sum(v);\n"
      "    if (mu > -100) v = rep_vector(mu, 3);\n    k += 1;\n  }\n"
      "  mu ~ normal(0, 1);\n  target += acc;\n}\n");
  if (m == nullptr) return;
  double lp = 0, grad = 0, mu = 0.5;
  char err[512]{};
  const int rc = abi9_grad_err(m, &mu, &lp, &grad, err, sizeof err);
  expect_true(std::string("a loop that sizes v after reading it: ") + err,
              rc == STANLI_EVAL_FAILED &&
                  std::string(err).find(": v was not assigned on this path") !=
                      std::string::npos);
  stanli_model_free(m);

  // A loop over data that reads v: where it reads v only when mu > x[i],
  // it never reads v at mu = -0.5, so both points are valid. CmdStan gives
  // lp 18.25 at mu = 0.5 and -0.125 at mu = -0.5 for both bodies.
  std::string data = "{\"N\": 50, \"x\": [0";
  for (int i = 1; i < 50; ++i) data += ", " + std::to_string(0.01 * i);
  data += "]}";
  for (const bool guarded : {true, false}) {
    m = from_stan(
        (std::string("data { int N; vector[N] x; }\n"
                     "parameters { real mu; }\n"
                     "model {\n  vector[0] v;\n"
                     "  if (mu > 0) v = rep_vector(mu, 3);\n"
                     "  mu ~ normal(0, 1);\n  for (i in 1:N) ") +
         (guarded ? "if (x[i] < mu) " : "") + "target += sum(v) * x[i];\n}\n")
            .c_str(),
        data.c_str());
    if (m == nullptr) return;
    const std::string what = guarded ? "loop, guarded read" : "loop";
    mu = 0.5;
    expect_true(
        what + ": assigned path evaluates",
        abi9_grad_err(m, &mu, &lp, &grad, err, sizeof err) == STANLI_EVAL_OK);
    expect_near(what + ": lp where the branch ran", lp, 18.25);
    expect_near(what + ": gradient where the branch ran", grad, 36.25);
    mu = -0.5;
    const int status = abi9_grad_err(m, &mu, &lp, &grad, err, sizeof err);
    if (guarded) {
      expect_true(what + ": other path evaluates: " + err,
                  status == STANLI_EVAL_OK);
      expect_near(what + ": lp where the branch did not run", lp, -0.125);
    } else {
      expect_true(what + ": an unassigned read stops the evaluation: " + err,
                  status == STANLI_EVAL_FAILED &&
                      std::string(err).find(": v was not assigned") !=
                          std::string::npos);
    }
    stanli_model_free(m);
  }

  // Generated quantities: s is 1.5 where the branch runs, as in CmdStan.
  m = from_stan(
      "parameters { real mu; }\n"
      "model { mu ~ normal(0, 1); }\n"
      "generated quantities {\n  real s;\n  {\n    vector[0] v;\n"
      "    if (mu > 0) v = rep_vector(mu, 3);\n    s = sum(v);\n  }\n}\n");
  if (m == nullptr) return;
  double row[2]{};
  mu = 0.5;
  expect_true("generated quantities where the branch ran",
              stanli_wa_row(m, &mu, row) == 0 && row[1] == 1.5);
  mu = -0.5;
  expect_true("generated quantities stop where the branch did not run",
              stanli_wa_row(m, &mu, row) != 0);
  stanli_model_free(m);
}

// Every indexed accessor answers an index out of range the same way: null
// for a string, STANLI_COMPILER_MESSAGE_NONE for a message kind.
void test_out_of_range_accessors() {
  stanli_model* m = from_stan(
      "parameters { real x; } model { x ~ normal(0, 1); }\n"
      "generated quantities { real y = x; }\n");
  if (m == nullptr) return;
  const int64_t n_messages = stanli_model_n_compiler_messages(m);
  for (int64_t i : {(int64_t)-1, n_messages}) {
    expect_true("model message kind out of range",
                stanli_model_compiler_message_kind(m, i) ==
                    STANLI_COMPILER_MESSAGE_NONE);
    expect_true("model message out of range",
                stanli_model_compiler_message(m, i) == nullptr);
  }
  for (int64_t i : {(int64_t)-1, stanli_wa_n_columns(m)})
    expect_true("write_array column name out of range",
                stanli_wa_column_name(m, i) == nullptr);
  for (int64_t i : {(int64_t)-1, stanli_n_constrained(m)})
    expect_true("constrained name out of range",
                stanli_constrained_name(m, i) == nullptr);
  for (int64_t i : {(int64_t)-1, stanli_n_reduce_sum_fallbacks(m)})
    expect_true("reduce_sum fallback out of range",
                stanli_reduce_sum_fallback(m, i) == nullptr);
  for (int i : {-1, STANLI_N_SAMPLER_COLS})
    expect_true("sampler column name out of range",
                stanli_sampler_column_name(i) == nullptr);
  stanli_model_free(m);

  stanli_compilation* c =
      abi9_compile_stan("parameters { real x; } model { x ~ normal(0, 1); }",
                        nullptr, nullptr, 0);
  expect_true("compilation", c != nullptr);
  if (c == nullptr) return;
  for (int64_t i : {(int64_t)-1, stanli_compilation_n_messages(c)}) {
    expect_true(
        "compilation message kind out of range",
        stanli_compilation_message_kind(c, i) == STANLI_COMPILER_MESSAGE_NONE);
    expect_true("compilation message out of range",
                stanli_compilation_message(c, i) == nullptr);
  }
  stanli_compilation_free(c);
}

// CmdStan's initialize retries a random start only when the model rejects
// it with a domain error; any other error stops it at once.
void test_init_retries_only_rejections() {
  const char* msg =
      "Unrecoverable error evaluating the log probability at "
      "the initial value: ";
  stanli_model* bad_index = from_stan(
      "parameters { real x; }\n"
      "model { array[2] real a = {1.0, 2.0}; int i = 3;\n"
      "  if (x > 1e10) i = 1; target += a[i]; }\n");
  stanli_model* rejects =
      from_stan("parameters { real x; } model { reject(\"always\"); }\n");
  if (bad_index == nullptr || rejects == nullptr) return;
  stanli_sample_opts o;
  stanli_sample_opts_init(&o);
  o.chains = 1;
  o.warmup = 10;
  o.samples = 10;
  std::vector<double> draws(10);
  char err[4096]{};
  int rc = abi9_sample_multi_metric(bad_index, &o, nullptr, 0, draws.data(),
                                    nullptr, nullptr, nullptr, nullptr, nullptr,
                                    nullptr, nullptr, nullptr, err, sizeof err);
  expect_true(
      std::string("an index error stops initialization at once: ") + err,
      rc == 1 && std::string(err).find(msg) != std::string::npos &&
          std::string(err).find("index") != std::string::npos);
  rc = abi9_sample_multi_metric(rejects, &o, nullptr, 0, draws.data(), nullptr,
                                nullptr, nullptr, nullptr, nullptr, nullptr,
                                nullptr, nullptr, err, sizeof err);
  expect_true(std::string("a reject is retried 100 times: ") + err,
              rc == 1 &&
                  std::string(err).find("no draw in 100 attempts") !=
                      std::string::npos &&
                  std::string(err).find("always") != std::string::npos);
  stanli_model_free(bad_index);
  stanli_model_free(rejects);
}

// capi.h: different models may be built and used on different threads at
// once. Two threads each build, evaluate and sample their own model, and
// get what a serial run gets. Run under ThreadSanitizer, this also checks
// the library's shared state (lowering, the message sink, chain threads).
void test_models_on_separate_threads() {
  struct Job {
    const char* mir;
    const char* data;
    std::vector<double> lp, values;
  };
  const auto run = [](Job& job) {
    const std::string mir = slurp(job.mir);
    char err[4096]{};
    stanli_model* m = stanli_model_new_with_opts(mir.c_str(), job.data, nullptr,
                                                 err, sizeof err);
    if (m == nullptr) return;
    const int64_t n = stanli_n_unconstrained(m);
    std::vector<double> q((size_t)n), grad((size_t)n);
    for (int k = 0; k < 50; ++k) {
      for (int64_t i = 0; i < n; ++i) q[(size_t)i] = 0.01 * (double)(k + i);
      double lp = 0;
      abi9_grad(m, q.data(), &lp, grad.data());
      job.lp.push_back(lp);
    }
    stanli_sample_opts o;
    stanli_sample_opts_init(&o);
    o.chains = 2;
    o.warmup = 30;
    o.samples = 30;
    o.num_threads = stanli_thread_safe() ? 2 : 1;
    const int64_t width = stanli_wa_n_columns(m) > 0 ? stanli_wa_n_columns(m)
                                                     : stanli_n_constrained(m);
    job.values.assign((size_t)(o.chains * stanli_n_stored_draws(&o) * width),
                      0.0);
    abi9_sample_multi_metric(m, &o, nullptr, 0, nullptr, nullptr,
                             job.values.data(), nullptr, nullptr, nullptr,
                             nullptr, nullptr, nullptr, err, sizeof err);
    stanli_model_free(m);
  };
  Job serial[2] = {{"tests/fixtures/gqrng.mir", R"({"N":3})", {}, {}},
                   {"tests/fixtures/es.mir", nullptr, {}, {}}};
  const std::string es_data = slurp("tests/fixtures/es.json");
  serial[1].data = es_data.c_str();
  Job parallel[2] = {serial[0], serial[1]};
  for (Job& job : serial) run(job);
  std::thread a(run, std::ref(parallel[0])), b(run, std::ref(parallel[1]));
  a.join();
  b.join();
  for (int j = 0; j < 2; ++j)
    expect_true(
        std::string("a model on its own thread matches a serial run: ") +
            serial[j].mir,
        !serial[j].lp.empty() && parallel[j].lp == serial[j].lp &&
            !serial[j].values.empty() &&
            same_bits(parallel[j].values, serial[j].values));
}

// Under STAN_THREADS each thread has its own autodiff stack, and a thread
// that a binding starts has none. multi_student_t uses the stack even in a
// double evaluation, so the bound on b needs it to unconstrain an init. That
// holds only while multi_student_t runs its var-tape kernel (mst_eval in
// runtime/kernels/matrix_fns.cpp builds a var nu); when it moves to
// runtime/stdlib/matrix this test needs another density that does. The
// oversized local makes write_array lower that branch as one large StanLIR
// region. Each call runs on a new thread of its own and must match the main
// thread.
void test_evaluation_on_new_threads() {
  if (!stanli_has_embedded_stanc()) return;
  const char* code = R"(
parameters {
  cholesky_factor_corr[2] L;
  real x;
  real<lower=multi_student_t_lpdf([L[2, 1]]' | 4, [0]', [[1]])> b;
}
model {
  L ~ lkj_corr_cholesky(2);
  x ~ normal(L[2, 1], 1);
  b ~ normal(3, 1);
}
generated quantities {
  real s = 0;
  if (L[2, 1] > 0) {
    matrix[1100, 1000] big = rep_matrix(L[2, 1], 1100, 1000);
    s = big[1, 1];
  }
}
)";
  const auto on_new_thread = [](const std::function<void()>& f) {
    std::thread t(f);
    t.join();
  };
  stanli_model* built = nullptr;
  on_new_thread([&] { built = from_stan(code); });
  expect_true("a model builds on a new thread", built != nullptr);
  stanli_model_free(built);
  stanli_model* m = from_stan(code);
  if (m == nullptr) return;
  const int64_t n = stanli_n_unconstrained(m);
  const int64_t width = stanli_n_output_columns(m);
  const char* inits = R"({"L":[[1,0],[0.6,0.8]],"x":0.3,"b":2})";
  std::vector<double> q((size_t)n);
  char err[4096]{};
  abi9_unconstrain_inits(m, inits, q.data(), err, sizeof err);

  // Each call returns its status and fills its output.
  using Call = std::function<int(std::vector<double>&)>;
  const std::vector<std::pair<const char*, Call>> calls = {
      {"stanli_unconstrain_inits",
       [&](std::vector<double>& out) {
         out.assign((size_t)n, 0.0);
         return abi9_unconstrain_inits(m, inits, out.data(), err, sizeof err);
       }},
      {"stanli_grad_err",
       [&](std::vector<double>& out) {
         out.assign((size_t)n + 1, 0.0);
         return abi9_grad_err(m, q.data(), &out[(size_t)n], out.data(), err,
                              sizeof err);
       }},
      {"stanli_grad_err without a gradient",
       [&](std::vector<double>& out) {
         out.assign(1, 0.0);
         return abi9_grad_err(m, q.data(), out.data(), nullptr, err,
                              sizeof err);
       }},
      {"stanli_grad",
       [&](std::vector<double>& out) {
         out.assign((size_t)n + 1, 0.0);
         return abi9_grad(m, q.data(), &out[(size_t)n], out.data());
       }},
      {"stanli_log_prob_batch",
       [&](std::vector<double>& out) {
         std::vector<double> qq = q;
         qq.insert(qq.end(), q.begin(), q.end());
         out.assign(2, 0.0);
         return stanli_log_prob_batch(m, qq.data(), 2, 1, 2, out.data(),
                                      nullptr, err, sizeof err);
       }},
      {"stanli_hessian",
       [&](std::vector<double>& out) {
         out.assign((size_t)(n * n + 1), 0.0);
         return abi9_hessian(m, q.data(), &out[(size_t)(n * n)], nullptr,
                             out.data(), err, sizeof err);
       }},
      {"stanli_wa_row",
       [&](std::vector<double>& out) {
         out.assign((size_t)width, 0.0);
         abi9_wa_seed(m, 7);
         return stanli_wa_row(m, q.data(), out.data());
       }},
      {"stanli_constrain",
       [&](std::vector<double>& out) {
         out.assign((size_t)stanli_n_constrained(m), 0.0);
         return stanli_constrain(m, q.data(), out.data());
       }},
      {"stanli_sample_stream_stats_init",
       [&](std::vector<double>& out) {
         out.assign((size_t)(10 * n), 0.0);
         return abi9_sample_stream_stats_init(m, 3, 10, 10, 0.8, q.data(),
                                              out.data(), nullptr, nullptr,
                                              nullptr, err, sizeof err);
       }},
      {"stanli_sample_walnuts_stats_init",
       [&](std::vector<double>& out) {
         out.assign((size_t)(10 * n), 0.0);
         return abi9_sample_walnuts_stats_init(
             m, 3, 1, 10, 10, 0.0, 2.0, q.data(), out.data(), nullptr, nullptr,
             nullptr, err, sizeof err);
       }},
      {"stanli_sample_multi_metric",
       [&](std::vector<double>& out) {
         stanli_sample_opts o;
         stanli_sample_opts_init(&o);
         o.seed = 3;
         o.chains = 1;
         o.warmup = 10;
         o.samples = 10;
         o.num_threads = 1;
         out.assign((size_t)(stanli_n_stored_draws(&o) * width), 0.0);
         return abi9_sample_multi_metric(
             m, &o, nullptr, 0, nullptr, nullptr, out.data(), nullptr, nullptr,
             nullptr, nullptr, nullptr, nullptr, err, sizeof err);
       }},
      {"stanli_laplace_whiten",
       [&](std::vector<double>& out) {
         const int64_t latent = 1;
         stanli_whitening* w = stanli_laplace_whiten(
             m, q.data(), 1, &latent, nullptr, nullptr, err, sizeof err);
         if (w == nullptr) return 1;
         out.assign((size_t)(2 * (n - 1)), 0.0);
         stanli_whitening_get_theta(w, &out[0], &out[(size_t)(n - 1)]);
         stanli_whitening_free(w);
         return 0;
       }},
  };
  for (const auto& [name, call] : calls) {
    std::vector<double> want, got;
    const int want_status = call(want);
    int got_status = -1;
    // C++17 lambdas cannot capture a structured binding by name.
    on_new_thread([&, &call = call] { got_status = call(got); });
    expect_true(std::string(name) + " on a new thread matches the main thread",
                want_status == 0 && got_status == 0 && same_bits(want, got));
  }
  stanli_model_free(m);

  char* mir = abi9_stan_to_mir_with_opts(code, nullptr, 0, err, sizeof err);
  char* payload = mir == nullptr
                      ? nullptr
                      : abi9_bridgestan_data("{}", mir, "lkj", err, sizeof err);
  stanli_string_free(mir);
  if (payload == nullptr) return;
  bs_model* bs = nullptr;
  on_new_thread([&] { bs = bs_model_construct(payload, 1, nullptr); });
  expect_true("a BridgeStan model builds on a new thread", bs != nullptr);
  bs_model_destruct(bs);
  bs = bs_model_construct(payload, 1, nullptr);
  stanli_string_free(payload);
  if (bs == nullptr) return;
  const std::vector<std::pair<const char*, Call>> bs_calls = {
      {"bs_log_density_gradient",
       [&](std::vector<double>& out) {
         out.assign((size_t)n + 1, 0.0);
         return bs_log_density_gradient(bs, true, true, q.data(),
                                        &out[(size_t)n], out.data(), nullptr);
       }},
      {"bs_param_constrain",
       [&](std::vector<double>& out) {
         out.assign((size_t)bs_param_num(bs, true, true), 0.0);
         bs_rng* rng = bs_rng_construct(5, nullptr);
         const int status = bs_param_constrain(bs, true, true, q.data(),
                                               out.data(), rng, nullptr);
         bs_rng_destruct(rng);
         return status;
       }},
      {"bs_param_unconstrain",
       [&](std::vector<double>& out) {
         const double theta[] = {1, 0.6, 0, 0.8, 0.3, 2};
         out.assign((size_t)n, 0.0);
         return bs_param_unconstrain(bs, theta, out.data(), nullptr);
       }},
      {"bs_param_unconstrain_json",
       [&](std::vector<double>& out) {
         out.assign((size_t)n, 0.0);
         return bs_param_unconstrain_json(bs, inits, out.data(), nullptr);
       }},
      {"bs_param_initialize",
       [&](std::vector<double>& out) {
         out.assign((size_t)n, 0.0);
         bs_rng* rng = bs_rng_construct(5, nullptr);
         const int status = bs_param_initialize(bs, inits, rng, 2.0, 100, true,
                                                out.data(), nullptr);
         bs_rng_destruct(rng);
         return status;
       }},
  };
  for (const auto& [name, call] : bs_calls) {
    std::vector<double> want, got;
    const int want_status = call(want);
    int got_status = -1;
    // C++17 lambdas cannot capture a structured binding by name.
    on_new_thread([&, &call = call] { got_status = call(got); });
    expect_true(std::string(name) + " on a new thread matches the main thread",
                want_status == 0 && got_status == 0 && same_bits(want, got));
  }
  bs_model_destruct(bs);
}

// The single-chain entry points check their arguments by the same rules.
void test_single_chain_arguments() {
  const std::string mir = slurp("tests/fixtures/es.mir");
  const std::string data = slurp("tests/fixtures/es.json");
  char err[4096]{};
  stanli_model* m = stanli_model_new_with_opts(mir.c_str(), data.c_str(),
                                               nullptr, err, sizeof err);
  if (m == nullptr) return;
  std::vector<double> draws((size_t)(10 * stanli_n_unconstrained(m)));
  expect_true("stream sampling checks delta",
              abi9_sample_stream_stats_init(m, 1, 10, 10, 0.05, nullptr,
                                            draws.data(), nullptr, nullptr,
                                            nullptr, err, sizeof err) != 0 &&
                  std::string(err) == "delta must be a number >= 0.1 and < 1");
  expect_true("stream sampling checks samples",
              abi9_sample_stream_stats_init(m, 1, 10, -1, 0.8, nullptr,
                                            draws.data(), nullptr, nullptr,
                                            nullptr, err, sizeof err) != 0 &&
                  std::string(err) == "samples must be an integer >= 0");
  expect_true(
      "pathfinder checks the chain id",
      abi9_run_pathfinder(m, 1, -1, 10, draws.data(), nullptr, nullptr, nullptr,
                          nullptr, nullptr, err, sizeof err) != 0 &&
          std::string(err) == "chain_id must be an integer >= 0");
  expect_true(
      "pathfinder checks num_draws",
      abi9_run_pathfinder(m, 1, 1, 0, draws.data(), nullptr, nullptr, nullptr,
                          nullptr, nullptr, err, sizeof err) != 0 &&
          std::string(err) == "num_draws must be an integer >= 1");
  stanli_model_free(m);
}

// The row every entry point writes has one definition in the C layer: the
// write_array columns when the model has them, the constrained parameters
// otherwise. Bindings read it from stanli_*output* instead of choosing.
void test_output_columns() {
  stanli_model* with_gq = from_stan(
      "parameters { vector[2] b; } model { b ~ normal(0, 1); }\n"
      "generated quantities { matrix[0, 2] w; real y = b[1]; }\n");
  stanli_model* without =
      from_stan("parameters { vector[2] b; } model { b ~ normal(0, 1); }\n");
  if (with_gq == nullptr || without == nullptr) return;
  for (stanli_model* m : {with_gq, without}) {
    const bool wa = stanli_wa_n_columns(m) > 0;
    const int64_t n = stanli_n_output_columns(m);
    expect_true("output width is the row width",
                n == (wa ? stanli_wa_n_columns(m) : stanli_n_constrained(m)));
    for (int64_t i = 0; i < n; ++i)
      expect_eq(
          "output column name", stanli_output_column_name(m, i),
          wa ? stanli_wa_column_name(m, i) : stanli_constrained_name(m, i));
    expect_true("output column name out of range",
                stanli_output_column_name(m, n) == nullptr);
    const int set =
        wa ? STANLI_WRITE_ARRAY_COLUMNS : STANLI_CONSTRAINED_COLUMNS;
    expect_true("output variables are the row's variables",
                stanli_n_variables(m, STANLI_OUTPUT_COLUMNS) ==
                    stanli_n_variables(m, set));
    for (int64_t v = 0; v < stanli_n_variables(m, set); ++v)
      expect_eq("output variable name",
                stanli_variable_name(m, STANLI_OUTPUT_COLUMNS, v),
                stanli_variable_name(m, set, v));
  }
  expect_true("the model with generated quantities has its columns",
              stanli_n_output_columns(with_gq) == 3 &&
                  std::string(stanli_output_column_name(with_gq, 2)) == "y");
  stanli_model_free(with_gq);
  stanli_model_free(without);
}

namespace {
// A GLM over enough rows that its kernel cuts them into chunks
// (row_kernel.hpp), and a chain's team runs the chunks with
// threads_per_chain > 1: the draws of 4 chains must not depend on
// threads_per_chain, with generated code and with the interpreter.
std::string row_split_data(int N, int K, int G) {
  std::ostringstream o;
  o.precision(17);
  o << "{\"N\":" << N << ",\"K\":" << K << ",\"G\":" << G << ",\"X\":[";
  for (int n = 0; n < N; ++n) {
    o << (n ? ",[" : "[");
    for (int k = 0; k < K; ++k)
      o << (k ? "," : "") << std::sin(0.37 * n + 1.3 * k) * (k + 1) * 0.5;
    o << "]";
  }
  o << "],\"y\":[";
  for (int n = 0; n < N; ++n)
    o << (n ? "," : "") << (std::sin(0.11 * n) + 0.3 * std::cos(n * 0.7) > 0);
  o << "],\"g\":[";
  for (int n = 0; n < N; ++n) o << (n ? "," : "") << 1 + (int64_t)n * G / N;
  o << "],\"Z\":[";
  for (int n = 0; n < N; ++n)
    o << (n ? "," : "") << 1.0 + 0.25 * std::sin(0.05 * n);
  o << "]}";
  return o.str();
}

void test_row_split_threads() {
  if (!stanli_thread_safe()) return;
  const std::string mir = slurp("tests/fixtures/row_split_glm.mir");
  const std::string data = row_split_data(50000, 3, 40);
  for (const bool interp : {false, true}) {
    if (interp) test_setenv("STANLI_DISABLE_JIT", "1");
    std::vector<double> first;
    // Chains one at a time, so that each may take min(tpc, P-cores)
    // threads (row_threads); then 4 chains at once at tpc 4, which the gate
    // shares out between them.
    const std::pair<int, int> runs[] = {{1, 1}, {2, 1}, {4, 1}, {8, 1}, {4, 4}};
    for (const auto& [tpc, chain_threads] : runs) {
      // The interpreter, slower, takes two points of the sweep.
      if (interp && (tpc == 2 || tpc == 8 || chain_threads > 1)) continue;
      stanli_model_opts mo;
      stanli_model_opts_init(&mo);
      mo.threads_per_chain = tpc;
      char err[8192]{};
      stanli_model* m = stanli_model_new_with_opts(mir.c_str(), data.c_str(),
                                                   &mo, err, sizeof err);
      const std::string what = std::string(interp ? "interpreter" : "JIT") +
                               ", threads_per_chain " + std::to_string(tpc) +
                               ", " + std::to_string(chain_threads) +
                               " chain threads";
      expect_true("row split model builds (" + what + "): " + err,
                  m != nullptr);
      if (m == nullptr) break;
      stanli_sample_opts opts;
      stanli_sample_opts_init(&opts);
      opts.chains = 4;
      opts.num_threads = chain_threads;
      // Short chains: the test is about bits, and sanitizer builds run it.
      opts.warmup = 6;
      opts.samples = 3;
      opts.max_depth = 3;
      opts.seed = 11;
      std::vector<double> draws((size_t)(4 * 3 * stanli_n_unconstrained(m)));
      const int rc = abi9_sample_multi_metric(
          m, &opts, nullptr, 0, draws.data(), nullptr, nullptr, nullptr,
          nullptr, nullptr, nullptr, nullptr, nullptr, err, sizeof err);
      expect_true("row split model samples (" + what + "): " + err, rc == 0);
      if (first.empty())
        first = draws;
      else
        expect_true("row split draws do not depend on threads (" + what + ")",
                    draws == first);
      stanli_model_free(m);
    }
    if (interp) test_unsetenv("STANLI_DISABLE_JIT");
  }
}
}  // namespace

// The structured *_unconstrain functions on leaves of sizes that Stan Math's
// *_free functions refuse: an argument error where the call runs (as
// CmdStan raises it), never a read past the input or a negative size, and
// no error from a call that does not run. A K by 0 sum_to_zero matrix once
// passed as a vector of K, so that an array of two of them read 6 values
// from a register of 5, and a single one returned a vector of zeros.
const char* unconstrain_sizes_code = R"(
data {
  int which;
  int K;
}
transformed data {
  int n = 0;
  if (which == 1)
    n = num_elements(sum_to_zero_unconstrain(rep_array(rep_matrix(0, 3, K), 2)));
  if (which == 2)
    n = num_elements(sum_to_zero_unconstrain(rep_matrix(0, 3, K)));
  if (which == 3) n = num_elements(simplex_unconstrain(rep_vector(0, K)));
  if (which == 4)
    n = num_elements(
        stochastic_column_unconstrain(rep_matrix(1.0 / max(K, 1), K, K)));
  if (which == 5)
    n = num_elements(stochastic_row_unconstrain(rep_matrix(0, 3, K)));
  if (which == 6)
    n = num_elements(cholesky_factor_cov_unconstrain(rep_matrix(0, 1, 4)));
  if (which == 7)
    n = num_elements(corr_matrix_unconstrain(rep_matrix(0, 2, 3)));
  if (which == 8) n = num_elements(sum_to_zero_unconstrain(rep_vector(0, K)));
  if (which == 9)
    n = num_elements(sum_to_zero_unconstrain(rep_array(rep_matrix(0, 3, K), 0)));
  if (which == 10)
    n = num_elements(cov_matrix_unconstrain(rep_matrix(0, K, K)));
  if (which == 11)
    n = num_elements(cholesky_factor_cov_unconstrain(diag_matrix(rep_vector(1, 3))[:, 1:K]));
}
parameters {
  real mu;
}
model {
  mu ~ normal(0, 1);
  if (which == 21)
    target += sum(sum_to_zero_unconstrain(rep_array(rep_matrix(mu, 3, K), 2))[1]);
  if (which == 22)
    target += sum(sum_to_zero_unconstrain(rep_matrix(mu, 3, K)));
  if (which == 23) target += sum(simplex_unconstrain(rep_vector(mu, K)));
  if (which == 24)
    target += sum(stochastic_row_unconstrain(rep_matrix(mu, 3, K)));
  if (which == 25)
    target += sum(cholesky_factor_cov_unconstrain(rep_matrix(mu, 1, 4)));
}
)";

void test_unconstrain_sizes() {
  if (!stanli_has_embedded_stanc()) return;
  const auto data = [](int which, int k) {
    return "{\"which\": " + std::to_string(which) +
           ", \"K\": " + std::to_string(k) + "}";
  };
  // Transformed data: the model fails to load, with the function's name.
  // The last two are sizes that the kernel passes on and Stan Math's own
  // check refuses, with its message.
  for (const auto& [which, name] : std::vector<std::pair<int, std::string>>{
           {1, "sum_to_zero_unconstrain"},
           {2, "sum_to_zero_unconstrain"},
           {3, "simplex_unconstrain"},
           {4, "stochastic_column_unconstrain"},
           {5, "stochastic_row_unconstrain"},
           {6, "cholesky_factor_cov_unconstrain"},
           {7, "corr_matrix_unconstrain"},
           {8, "sum_to_zero_unconstrain"},
           {10, "cov_matrix_free"},
           {11, "cholesky_factor_free"}}) {
    char err[8192]{};
    stanli_model* m =
        abi9_model_new_from_stan(unconstrain_sizes_code, data(which, 0).c_str(),
                                 nullptr, err, sizeof err);
    expect_true("transformed data " + name + " (case " + std::to_string(which) +
                    ") refuses its size: " + err,
                m == nullptr && std::strstr(err, name.c_str()) != nullptr);
    if (m) stanli_model_free(m);
  }
  // Sizes that Stan Math takes, and calls that do not run: the model loads.
  for (const auto& [which, k] : std::vector<std::pair<int, int>>{
           {0, 0}, {9, 0}, {1, 2}, {2, 2}, {4, 2}, {8, 1}, {11, 2}}) {
    stanli_model* m = from_stan(unconstrain_sizes_code, data(which, k).c_str());
    expect_true("unconstrain sizes case " + std::to_string(which) +
                    " K=" + std::to_string(k) + " loads",
                m != nullptr);
    if (m) stanli_model_free(m);
  }
  // The model block: the gradient fails with the function's name, and the
  // same model evaluates when the call does not run.
  for (const auto& [which, name] : std::vector<std::pair<int, std::string>>{
           {0, ""},
           {21, "sum_to_zero_unconstrain"},
           {22, "sum_to_zero_unconstrain"},
           {23, "simplex_unconstrain"},
           {24, "stochastic_row_unconstrain"},
           {25, "cholesky_factor_cov_unconstrain"}}) {
    stanli_model* m = from_stan(unconstrain_sizes_code, data(which, 0).c_str());
    if (!m) continue;
    const double q = 0.25;
    double lp = 0.0, g = 0.0;
    char err[8192]{};
    const int rc = abi9_grad_err(m, &q, &lp, &g, err, sizeof err);
    if (name.empty())
      expect_true("unconstrain sizes: the model evaluates when no call runs",
                  rc == STANLI_EVAL_OK && lp == -0.5 * q * q && g == -q);
    else
      expect_true(
          "model block " + name + " (case " + std::to_string(which) +
              ") refuses its size: " + err,
          rc != STANLI_EVAL_OK && std::strstr(err, name.c_str()) != nullptr);
    stanli_model_free(m);
  }
}

// A conditional arm whose structured unconstrain has a size that Stan Math
// refuses always throws, and its empty placeholder result takes the other
// arm's shape: the model loads, evaluates when the arm does not run, and
// fails with the function's argument error when it does. Lowering once
// refused the model because the arms had different shapes. Cases 5 and 6
// check that the same call in an if statement behaves the same way.
const char* unconstrain_ternary_code = R"(
data {
  int which;
}
parameters {
  real mu;
}
model {
  mu ~ normal(0, 1);
  if (which == 1)
    target += sum(mu > 0 ? cov_matrix_unconstrain(rep_matrix(mu, 2, 3))
                         : rep_vector(0, 3));
  if (which == 2)
    target += sum(mu <= 0 ? rep_vector(0, 3)
                          : cov_matrix_unconstrain(rep_matrix(mu, 2, 3)));
  if (which == 3)
    target += sum(mu > 0 ? cov_matrix_unconstrain(rep_matrix(mu, 2, 3))
                         : rep_vector(mu, 3));
  if (which == 4)
    target += sum(mu <= 0 ? rep_vector(mu, 3)
                          : cov_matrix_unconstrain(rep_matrix(mu, 2, 3)));
  if (which == 5) {
    vector[3] v = rep_vector(mu, 3);
    if (mu > 0) v = cov_matrix_unconstrain(rep_matrix(mu, 2, 3));
    target += sum(v);
  }
  if (which == 6) {
    vector[3] v;
    if (mu > 0)
      v = cov_matrix_unconstrain(rep_matrix(mu, 2, 3));
    else
      v = rep_vector(mu, 3);
    target += sum(v);
  }
}
)";

void test_unconstrain_ternary() {
  if (!stanli_has_embedded_stanc()) return;
  for (const int which : {1, 2, 3, 4, 5, 6}) {
    const std::string data = "{\"which\": " + std::to_string(which) + "}";
    const std::string tag =
        "unconstrain ternary (case " + std::to_string(which) + ")";
    stanli_model* m = from_stan(unconstrain_ternary_code, data.c_str());
    expect_true(tag + " loads", m != nullptr);
    if (!m) continue;
    {
      const double q = -0.25;
      double lp = 0.0, g = 0.0;
      char err[8192]{};
      const int rc = abi9_grad_err(m, &q, &lp, &g, err, sizeof err);
      // Cases 3 to 6 add the surviving arm's sum(rep_vector(mu, 3)).
      const double k = which >= 3 ? 3.0 : 0.0;
      expect_true(
          tag + " evaluates when the refused arm does not run: " + err,
          rc == STANLI_EVAL_OK && lp == -0.5 * q * q + k * q && g == -q + k);
    }
    {
      const double q = 0.25;
      double lp = 0.0, g = 0.0;
      char err[8192]{};
      const int rc = abi9_grad_err(m, &q, &lp, &g, err, sizeof err);
      // Stan Math's check_square throws std::invalid_argument, which
      // CmdStan treats as an error rather than a rejected point.
      expect_true(tag + " fails when the refused arm runs: " + err,
                  rc == STANLI_EVAL_FAILED &&
                      std::strstr(err, "cov_matrix_unconstrain") != nullptr);
    }
    stanli_model_free(m);
  }
}

// categorical_logit_glm with no covariates: X is N by 0, beta is 0 by C and
// alpha holds the C intercepts, which Stan Math takes. The kernel once found
// the class count as beta's size over X's columns, 0 / 0. The log density
// is sum_n alpha[y_n] - N log_sum_exp(alpha), and its gradient in alpha is
// count_c - N softmax(alpha)_c.
void test_categorical_logit_glm_no_covariates() {
  if (!stanli_has_embedded_stanc()) return;
  const char* active = R"(
data {
  int N;
  int C;
  array[N] int<lower=1, upper=C> y;
  matrix[N, 0] X;
  matrix[0, C] beta;
}
parameters {
  vector[C] alpha;
}
model {
  target += categorical_logit_glm_lpmf(y | X, alpha, beta);
}
)";
  const char* active_beta = R"(
data {
  int N;
  int C;
  array[N] int<lower=1, upper=C> y;
  matrix[N, 0] X;
}
parameters {
  vector[C] alpha;
  matrix[0, C] beta;
}
model {
  y ~ categorical_logit_glm(X, alpha, beta);
}
)";
  // Only data: under ~ the term drops out, but Stan Math still checks it.
  const char* all_data = R"(
data {
  int N;
  int C;
  array[N] int<lower=1, upper=C> y;
  matrix[N, 0] X;
  matrix[0, C] beta;
  vector[C] alpha;
}
parameters {
  real mu;
}
model {
  y ~ categorical_logit_glm(X, alpha, beta);
  mu ~ normal(0, 1);
}
)";
  for (const int n : {0, 3, 40}) {
    for (const int c : {1, 3}) {
      std::vector<int> y(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) y[static_cast<size_t>(i)] = 1 + (i * 2) % c;
      std::string ys = "[", xs = "[";
      for (int i = 0; i < n; ++i) {
        ys += (i ? "," : "") + std::to_string(y[static_cast<size_t>(i)]);
        xs += i ? ",[]" : "[]";
      }
      ys += "]";
      xs += "]";
      std::string alpha_json = "[";
      std::vector<double> alpha(static_cast<size_t>(c));
      for (int k = 0; k < c; ++k) {
        alpha[static_cast<size_t>(k)] = 0.3 * k - 0.2;
        alpha_json += (k ? "," : "") + std::to_string(0.3 * k - 0.2);
      }
      alpha_json += "]";
      const std::string data = "{\"N\": " + std::to_string(n) +
                               ", \"C\": " + std::to_string(c) +
                               ", \"y\": " + ys + ", \"X\": " + xs +
                               ", \"beta\": [], \"alpha\": " + alpha_json + "}";
      double lse = -std::numeric_limits<double>::infinity();
      for (double a : alpha) lse = std::max(lse, a);
      double tail = 0.0;
      for (double a : alpha) tail += std::exp(a - lse);
      lse += std::log(tail);
      double want_lp = 0.0;
      std::vector<double> want_g(static_cast<size_t>(c));
      for (int k = 0; k < c; ++k)
        want_g[static_cast<size_t>(k)] =
            -n * std::exp(alpha[static_cast<size_t>(k)] - lse);
      for (int i = 0; i < n; ++i) {
        want_lp += alpha[static_cast<size_t>(y[static_cast<size_t>(i)] - 1)];
        want_g[static_cast<size_t>(y[static_cast<size_t>(i)] - 1)] += 1.0;
      }
      want_lp -= n * lse;
      const std::string tag =
          "categorical_logit_glm no covariates N=" + std::to_string(n) +
          " C=" + std::to_string(c);
      for (const char* code : {active, active_beta}) {
        stanli_model* m = from_stan(code, data.c_str());
        if (!m) continue;
        std::vector<double> g(static_cast<size_t>(c), 0.0);
        double lp = 0.0;
        char err[8192]{};
        const int rc =
            abi9_grad_err(m, alpha.data(), &lp, g.data(), err, sizeof err);
        expect_true(tag + " evaluates: " + err, rc == STANLI_EVAL_OK);
        // ~ drops nothing here: categorical_logit_glm has no constant term.
        expect_near(tag + (code == active ? " lp" : " lp (beta a parameter)"),
                    lp, want_lp);
        for (int k = 0; k < c; ++k)
          expect_near(tag + " gradient " + std::to_string(k),
                      g[static_cast<size_t>(k)],
                      want_g[static_cast<size_t>(k)]);
        stanli_model_free(m);
      }
      stanli_model* m = from_stan(all_data, data.c_str());
      if (!m) continue;
      const double q = 0.5;
      double lp = 0.0, g = 0.0;
      char err[8192]{};
      const int rc = abi9_grad_err(m, &q, &lp, &g, err, sizeof err);
      expect_true(tag + " with only data under ~: " + err,
                  rc == STANLI_EVAL_OK && lp == -0.5 * q * q && g == -q);
      stanli_model_free(m);
    }
  }
}

void test_n_stored_draws_overflow() {
  const int imax = std::numeric_limits<int>::max();
  stanli_sample_opts o;
  stanli_sample_opts_init(&o);
  o.chains = 1;
  o.warmup = imax;
  o.samples = imax;
  o.thin = 2;
  o.save_warmup = 1;
  const int64_t expected_half = ((int64_t)imax - 1) / 2 + 1;
  expect_true("n_stored_draws near INT_MAX thin=2 save_warmup=1",
              stanli_n_stored_draws(&o) == 2 * expected_half);
  o.save_warmup = 0;
  expect_true("n_stored_draws near INT_MAX thin=2 save_warmup=0",
              stanli_n_stored_draws(&o) == expected_half);
  o.thin = imax;
  o.save_warmup = 1;
  expect_true("n_stored_draws near INT_MAX thin=INT_MAX save_warmup=1",
              stanli_n_stored_draws(&o) == 2);
  o.warmup = 0;
  o.samples = 0;
  expect_true("n_stored_draws zero draws thin=INT_MAX",
              stanli_n_stored_draws(&o) == 0);

  stanli_fixed_param_opts fo;
  stanli_fixed_param_opts_init(&fo);
  fo.samples = imax;
  fo.thin = imax;
  expect_true("fixed_param_n_draws INT_MAX/INT_MAX",
              stanli_fixed_param_n_draws(&fo) == 1);
  fo.thin = 2;
  expect_true("fixed_param_n_draws INT_MAX/2",
              stanli_fixed_param_n_draws(&fo) == expected_half);
  fo.samples = 1;
  fo.thin = imax;
  expect_true("fixed_param_n_draws 1/INT_MAX",
              stanli_fixed_param_n_draws(&fo) == 1);
}

void test_cran_limit_cores_parser() {
  expect_true("limit cores true", stanli::cran_limit_cores_value("true"));
  expect_true("limit cores TRUE", stanli::cran_limit_cores_value("TRUE"));
  expect_true("limit cores 1", stanli::cran_limit_cores_value("1"));
  expect_true("limit cores 2", stanli::cran_limit_cores_value("2"));
  expect_true("limit cores warn", stanli::cran_limit_cores_value("warn"));
  expect_true("limit cores false", !stanli::cran_limit_cores_value("false"));
  expect_true("limit cores FALSE", !stanli::cran_limit_cores_value("FALSE"));
  expect_true("limit cores 0", !stanli::cran_limit_cores_value("0"));
  expect_true("limit cores empty", !stanli::cran_limit_cores_value(""));
  expect_true("limit cores unset", !stanli::cran_limit_cores_value(nullptr));
  const char* prev = std::getenv("_R_CHECK_LIMIT_CORES_");
  const std::string saved = prev ? prev : "";
  const bool had_prev = prev != nullptr;
  test_setenv("_R_CHECK_LIMIT_CORES_", "true");
  expect_true("auto_threads_per_chain(1) <= 2 under _R_CHECK_LIMIT_CORES_",
              stanli_auto_threads_per_chain(1) <= 2);
  expect_true("auto_threads_per_chain(2) == 1 under _R_CHECK_LIMIT_CORES_",
              stanli_auto_threads_per_chain(2) == 1);
  if (had_prev) {
    test_setenv("_R_CHECK_LIMIT_CORES_", saved.c_str());
  } else {
    test_unsetenv("_R_CHECK_LIMIT_CORES_");
  }
}

void test_abi9_struct_size_has_print_and_grad() {
  expect_true("ABI version is 11",
              STANLI_ABI_VERSION == 11 && stanli_abi_version() == 11);
  {
    // stanli_ebfmi: chain-major (n_chains, n_draws, STANLI_N_SAMPLER_COLS).
    const double e0[4] = {1.0, 2.0, 1.0, 0.0};
    const double e1[4] = {5.0, 5.0, 5.0, 5.0};
    std::vector<double> stats((size_t)(2 * 4 * STANLI_N_SAMPLER_COLS), 0.0);
    for (int i = 0; i < 4; ++i) {
      stats[(size_t)(i * STANLI_N_SAMPLER_COLS + 6)] = e0[i];
      stats[(size_t)((4 + i) * STANLI_N_SAMPLER_COLS + 6)] = e1[i];
    }
    double out[2] = {-1.0, -1.0};
    expect_true("stanli_ebfmi ok", stanli_ebfmi(stats.data(), 2, 4, out) == 0);
    expect_true("stanli_ebfmi hand value", std::fabs(out[0] - 1.5) < 1e-15);
    expect_true("stanli_ebfmi flat chain is NaN", std::isnan(out[1]));
    expect_true("stanli_ebfmi bad args",
                stanli_ebfmi(nullptr, -1, 4, out) != 0);
    double empty_out[2] = {0.0, 0.0};
    expect_true("stanli_ebfmi zero draws ok",
                stanli_ebfmi(nullptr, 2, 0, empty_out) == 0 &&
                    std::isnan(empty_out[0]) && std::isnan(empty_out[1]));
    // stanli_format_summary: two-call sizing matches output.
    const char* names[1] = {"mu"};
    double row[STANLI_N_SUMMARY_STATS]{};
    row[STANLI_STAT_MEAN] = 1.0;
    row[STANLI_STAT_MCSE_MEAN] = 0.1;
    row[STANLI_STAT_SD] = 0.5;
    row[STANLI_STAT_MCSE_SD] = 0.02;
    row[STANLI_STAT_Q5] = 0.2;
    row[STANLI_STAT_Q50] = 1.0;
    row[STANLI_STAT_Q95] = 1.8;
    row[STANLI_STAT_ESS_BULK] = 100.0;
    row[STANLI_STAT_ESS_TAIL] = 200.0;
    row[STANLI_STAT_RHAT] = 1.001;
    const int64_t need = stanli_format_summary(names, row, 1, nullptr, 0);
    expect_true("stanli_format_summary need > 1", need > 1);
    std::string buf((size_t)need, '\0');
    const int64_t got =
        stanli_format_summary(names, row, 1, buf.data(), buf.size());
    expect_true("stanli_format_summary size matches", got == need);
    expect_true("stanli_format_summary contains header and param",
                buf.find("ESS_bulk") != std::string::npos &&
                    buf.find("mu") != std::string::npos);
  }
  if (!stanli_has_embedded_stanc()) return;

  // stanli_model_has_print across plain, TD, model, TP, GQ, and UDF print.
  const struct {
    const char* name;
    const char* code;
    int want;
  } cases[] = {
      {"plain", "parameters { real x; } model { x ~ std_normal(); }", 0},
      {"model_print",
       "parameters { real x; } model { print(x); x ~ std_normal(); }", 1},
      {"tp_print",
       "parameters { real x; } transformed parameters { real y = x; print(y); }"
       " model { x ~ std_normal(); }",
       1},
      {"gq_print",
       "parameters { real x; } model { x ~ std_normal(); }"
       " generated quantities { print(x); }",
       1},
      {"udf_print",
       "functions { real f(real a) { print(a); return a; } }"
       " parameters { real x; } model { x ~ normal(f(0), 1); }",
       1},
      {"integrate_1d_print",
       "functions {"
       "  real integrand(real x, real xc, array[] real theta,"
       "                 data array[] real x_r, data array[] int x_i) {"
       "    print(x);"
       "    return theta[1] * x;"
       "  }"
       "}"
       "parameters { real a; }"
       "model {"
       "  target += integrate_1d(integrand, 0, 1, {a}, rep_array(0.0, 0),"
       "                         rep_array(0, 0));"
       "  a ~ std_normal();"
       "}",
       1},
  };
  for (const auto& c : cases) {
    char err[4096]{};
    stanli_model* m = stanli_model_new_from_stan(c.code, nullptr, "{}", nullptr,
                                                 err, sizeof err);
    expect_true(std::string("has_print build ") + c.name + ": " + err,
                m != nullptr);
    if (m) {
      expect_true(std::string("stanli_model_has_print ") + c.name,
                  stanli_model_has_print(m) == c.want);
      stanli_model_free(m);
    }
  }

  // struct_size validation + backward-compat zero-defaulting of trailing
  // fields.
  const char* sigma_code =
      "parameters { real<lower=0> sigma; } model { sigma ~ normal(0, 1); }";
  char err[4096]{};
  stanli_model_opts bad_opts;
  stanli_model_opts_init(&bad_opts);
  bad_opts.struct_size = 0;
  expect_true("model_opts struct_size=0 rejected",
              stanli_model_new_from_stan(sigma_code, nullptr, "{}", &bad_opts,
                                         err, sizeof err) == nullptr &&
                  std::strstr(err, "struct_size") != nullptr);
  bad_opts.struct_size = sizeof(size_t) - 1;
  err[0] = '\0';
  expect_true("model_opts struct_size<sizeof(size_t) rejected",
              stanli_model_new_from_stan(sigma_code, nullptr, "{}", &bad_opts,
                                         err, sizeof err) == nullptr &&
                  std::strstr(err, "struct_size") != nullptr);
  bad_opts.struct_size = sizeof(stanli_model_opts) + 8;
  err[0] = '\0';
  expect_true("model_opts struct_size>sizeof rejected",
              stanli_model_new_from_stan(sigma_code, nullptr, "{}", &bad_opts,
                                         err, sizeof err) == nullptr &&
                  std::strstr(err, "struct_size") != nullptr);

  // Smaller struct_size succeeds and zero-defaults trailing fields.
  stanli_model_opts old_opts;
  stanli_model_opts_init(&old_opts);
  old_opts.struct_size = offsetof(stanli_model_opts, parallel_blas);
  old_opts.parallel_blas = 1;  // past struct_size, must be ignored/zeroed
  stanli_model* sm = stanli_model_new_from_stan(sigma_code, nullptr, "{}",
                                                &old_opts, err, sizeof err);
  expect_true(std::string("smaller model_opts accepted: ") + err,
              sm != nullptr);
  if (sm) {
    // jacobian = 1 vs jacobian = 0 gradients on sigma ~ normal(0, 1).
    const double q = 0.2;
    double lp1 = 0, g1 = 0, lp0 = 0, g0 = 0;
    expect_true(
        "stanli_grad jacobian=1 ok",
        stanli_grad(sm, &q, 1, &lp1, &g1, err, sizeof err) == STANLI_EVAL_OK);
    expect_true(
        "stanli_grad jacobian=0 ok",
        stanli_grad(sm, &q, 0, &lp0, &g0, err, sizeof err) == STANLI_EVAL_OK);
    expect_true("stanli_grad jacobian difference matches q",
                std::fabs((lp1 - lp0) - q) < 1e-12);
    expect_true("stanli_grad jacobian grad matches 1 - exp(2q) vs -exp(2q)",
                std::fabs(g1 - (1.0 - std::exp(2.0 * q))) < 1e-12 &&
                    std::fabs(g0 - (-std::exp(2.0 * q))) < 1e-12);

    // Invalid struct_size on callbacks and sample_report rejected loudly.
    stanli_sample_opts so;
    stanli_sample_opts_init(&so);
    so.chains = 1;
    so.warmup = 1;
    so.samples = 1;
    stanli_run_callbacks bad_cb;
    stanli_run_callbacks_init(&bad_cb);
    bad_cb.struct_size = sizeof(stanli_run_callbacks) + 8;
    err[0] = '\0';
    expect_true(
        "callbacks struct_size>sizeof rejected",
        stanli_sample(sm, &so, nullptr, nullptr, nullptr, nullptr, nullptr,
                      &bad_cb, nullptr, err, sizeof err) != 0 &&
            std::strstr(err, "struct_size") != nullptr);
    stanli_sample_report bad_rep;
    stanli_sample_report_init(&bad_rep);
    bad_rep.struct_size = 0;
    err[0] = '\0';
    expect_true(
        "sample_report struct_size=0 rejected",
        stanli_sample(sm, &so, nullptr, nullptr, nullptr, nullptr, nullptr,
                      nullptr, &bad_rep, err, sizeof err) != 0 &&
            std::strstr(err, "struct_size") != nullptr);

    // Multi-chain shortened report array must be indexed by caller's stride,
    // without touching trailing canary bytes, and mismatched strides rejected.
    struct ShortSampleReport {
      size_t struct_size;
      double warmup_seconds;
      double sampling_seconds;
      int64_t n_divergent;
      int64_t n_max_treedepth;
      int64_t n_grad_evals;
    };
    static_assert(sizeof(ShortSampleReport) ==
                      offsetof(stanli_sample_report, setup_seconds),
                  "ShortSampleReport layout must prefix stanli_sample_report");
    so.chains = 2;
    so.warmup = 10;
    so.samples = 10;
    so.num_threads = 1;
    std::vector<unsigned char> raw_reports(2 * sizeof(stanli_sample_report),
                                           0xA5);
    auto* short_reps = reinterpret_cast<ShortSampleReport*>(raw_reports.data());
    for (int c = 0; c < 2; ++c) {
      short_reps[c] = ShortSampleReport{};
      short_reps[c].struct_size = sizeof(ShortSampleReport);
    }
    const int64_t n_stored = stanli_n_stored_draws(&so);
    std::vector<double> stats((size_t)(2 * n_stored * STANLI_N_SAMPLER_COLS),
                              0.0);
    err[0] = '\0';
    const int short_rc = stanli_sample(
        sm, &so, nullptr, nullptr, nullptr, stats.data(), nullptr, nullptr,
        reinterpret_cast<stanli_sample_report*>(short_reps), err, sizeof err);
    expect_true("multi-chain shortened sample_report succeeds", short_rc == 0);
    expect_true("multi-chain shortened sample_report populates both chains",
                short_reps[0].struct_size == sizeof(ShortSampleReport) &&
                    short_reps[1].struct_size == sizeof(ShortSampleReport) &&
                    short_reps[0].n_grad_evals > 0 &&
                    short_reps[1].n_grad_evals > 0);
    bool canary_ok = true;
    for (size_t i = 2 * sizeof(ShortSampleReport); i < raw_reports.size(); ++i)
      if (raw_reports[i] != 0xA5) canary_ok = false;
    expect_true("multi-chain shortened sample_report leaves canary untouched",
                canary_ok);
    char warn_buf[4096];
    short_reps[1].n_divergent = 3;
    const int64_t warn_need = stanli_sampling_warnings(
        &so, reinterpret_cast<const stanli_sample_report*>(short_reps),
        stats.data(), warn_buf, sizeof warn_buf);
    expect_true("sampling_warnings honors shortened report stride",
                warn_need > 1 && std::strstr(warn_buf, "3 of 20") != nullptr);

    stanli_sample_report mixed_reps[2];
    stanli_sample_report_init(&mixed_reps[0]);
    stanli_sample_report_init(&mixed_reps[1]);
    mixed_reps[1].struct_size = sizeof(ShortSampleReport);
    err[0] = '\0';
    expect_true(
        "multi-chain inconsistent sample_report struct_size rejected",
        stanli_sample(sm, &so, nullptr, nullptr, nullptr, nullptr, nullptr,
                      nullptr, mixed_reps, err, sizeof err) != 0 &&
            std::strstr(err, "struct_size") != nullptr);
    expect_true("sampling_warnings rejects inconsistent report struct_size",
                stanli_sampling_warnings(&so, mixed_reps, stats.data(),
                                         warn_buf, sizeof warn_buf) == 0);
    stanli_model_free(sm);
  }
}

void test_capi_null_handle_matrix() {
  struct NullCase {
    const char* name;
    bool (*check)();
  };
  static const NullCase kCases[] = {
      {"model_new_with_opts(null mir)",
       [] {
         char err[256] = "";
         return stanli_model_new_with_opts(nullptr, "{}", nullptr, err,
                                           sizeof err) == nullptr &&
                err[0] != '\0';
       }},
      {"model_new_with_opts(null data_json)",
       [] {
         const std::string mir = slurp("tests/fixtures/es.mir");
         char err[256] = "";
         // es.mir requires data, so it must fail cleanly with a data error
         // rather than crashing on std::string(nullptr).
         stanli_model* m = stanli_model_new_with_opts(mir.c_str(), nullptr,
                                                      nullptr, err, sizeof err);
         if (m != nullptr) stanli_model_free(m);
         return m == nullptr && err[0] != '\0';
       }},
      {"model_new_with_opts(null data_json empty model)",
       [] {
         if (!stanli_has_embedded_stanc()) return true;
         char err[256] = "";
         stanli_compilation* c = stanli_compile_stan(
             "parameters { real x; } model { x ~ normal(0, 1); }", "null.stan",
             nullptr, 0, 1);
         if (c == nullptr || stanli_compilation_mir(c) == nullptr) {
           stanli_compilation_free(c);
           return false;
         }
         stanli_model* m = stanli_model_new_with_opts(
             stanli_compilation_mir(c), nullptr, nullptr, err, sizeof err);
         stanli_compilation_free(c);
         const bool ok = m != nullptr;
         stanli_model_free(m);
         return ok;
       }},
      {"model_new_from_stan(null code)",
       [] {
         char err[256] = "";
         return stanli_model_new_from_stan(nullptr, "x.stan", "{}", nullptr,
                                           err, sizeof err) == nullptr &&
                err[0] != '\0';
       }},
      {"compilation accessors(null)",
       [] {
         stanli_compilation_free(nullptr);
         return stanli_compilation_mir(nullptr) == nullptr &&
                stanli_compilation_error(nullptr) == nullptr &&
                stanli_compilation_n_messages(nullptr) == 0 &&
                stanli_compilation_message_kind(nullptr, 0) ==
                    STANLI_COMPILER_MESSAGE_NONE &&
                stanli_compilation_message(nullptr, 0) == nullptr;
       }},
      {"data_declarations accessors(null)",
       [] {
         char err[256] = "";
         stanli_data_declarations_free(nullptr);
         return stanli_data_declarations_new(nullptr, err, sizeof err) ==
                    nullptr &&
                stanli_parameter_declarations_new(nullptr, err, sizeof err) ==
                    nullptr &&
                stanli_data_declarations_n(nullptr) == 0 &&
                stanli_data_declaration_name(nullptr, 0) == nullptr &&
                stanli_data_declaration_type(nullptr, 0) == -1 &&
                stanli_type_kind_of(nullptr, 0) == STANLI_TYPE_NONE &&
                stanli_type_n_array_dims(nullptr, 0) == -1 &&
                stanli_type_n_dims(nullptr, 0) == -1 &&
                stanli_type_dim(nullptr, 0, 0) == -1 &&
                stanli_type_n_parts(nullptr, 0) == 0 &&
                stanli_type_part(nullptr, 0, 0) == -1;
       }},
      {"model accessors(null)",
       [] {
         stanli_model_free(nullptr);
         stanli_wa_seed(nullptr, 1, 1);
         return stanli_model_has_print(nullptr) == 0 &&
                stanli_n_unconstrained(nullptr) == 0 &&
                stanli_n_constrained(nullptr) == 0 &&
                stanli_constrained_name(nullptr, 0) == nullptr &&
                stanli_n_param_blocks(nullptr) == 0 &&
                stanli_param_block_name(nullptr, 0) == nullptr &&
                stanli_param_block_size(nullptr, 0) == -1 &&
                stanli_wa_n_columns(nullptr) == 0 &&
                stanli_wa_n_generated_start(nullptr) == 0 &&
                stanli_wa_column_name(nullptr, 0) == nullptr &&
                stanli_n_output_columns(nullptr) == 0 &&
                stanli_output_column_name(nullptr, 0) == nullptr &&
                stanli_model_n_compiler_messages(nullptr) == 0 &&
                stanli_model_compiler_message_kind(nullptr, 0) ==
                    STANLI_COMPILER_MESSAGE_NONE &&
                stanli_model_compiler_message(nullptr, 0) == nullptr &&
                stanli_n_variables(nullptr, STANLI_OUTPUT_COLUMNS) == 0 &&
                stanli_variable_name(nullptr, STANLI_OUTPUT_COLUMNS, 0) ==
                    nullptr &&
                stanli_variable_n_dims(nullptr, STANLI_OUTPUT_COLUMNS, 0) ==
                    0 &&
                stanli_variable_dim(nullptr, STANLI_OUTPUT_COLUMNS, 0, 0) ==
                    0 &&
                stanli_variable_n_annotations(nullptr, STANLI_OUTPUT_COLUMNS,
                                              0) == 0 &&
                stanli_variable_annotation(nullptr, STANLI_OUTPUT_COLUMNS, 0,
                                           0) == nullptr &&
                stanli_resume_size(nullptr) == 0 &&
                stanli_reduce_sum_count(nullptr) == 0 &&
                stanli_n_reduce_sum_fallbacks(nullptr) == 0 &&
                stanli_reduce_sum_fallback(nullptr, 0) == nullptr &&
                stanli_transformed_data_rng(nullptr) == 0;
       }},
      {"whitening and sparse_factor accessors(null)",
       [] {
         double buf = 0.0;
         int64_t i64 = 0;
         stanli_whitening_report wr;
         stanli_whitening_report_init(&wr);
         stanli_whitening_get_report(nullptr, &wr);
         stanli_whitening_get_report(nullptr, nullptr);
         stanli_whitening_get_spec(nullptr, nullptr, nullptr, nullptr, nullptr,
                                   nullptr, nullptr, nullptr, nullptr);
         stanli_whitening_get_theta(nullptr, nullptr, nullptr);
         stanli_whitening_free(nullptr);
         stanli_sparse_factor_stats(nullptr, &i64, &buf);
         stanli_sparse_factor_get(nullptr, nullptr, nullptr, nullptr, nullptr,
                                  nullptr);
         stanli_sparse_factor_free(nullptr);
         char err[256] = "";
         return stanli_whitening_outer_message(nullptr) == nullptr &&
                stanli_whitening_n_warnings(nullptr) == 0 &&
                stanli_whitening_warning(nullptr, 0) == nullptr &&
                stanli_whitening_get_precision(nullptr, &buf) != 0 &&
                stanli_sparse_factor_nnz(nullptr) == 0 &&
                stanli_sparse_factor_lowrank(nullptr, 1, nullptr, nullptr,
                                             nullptr, nullptr, err,
                                             sizeof err) != 0;
       }},
      {"init and check functions(null)",
       [] {
         stanli_run_callbacks_init(nullptr);
         stanli_model_opts_init(nullptr);
         stanli_laplace_whiten_opts_init(nullptr);
         stanli_whitening_report_init(nullptr);
         stanli_walnuts_opts_init(nullptr);
         stanli_pathfinder_init_opts_init(nullptr);
         stanli_sample_opts_init(nullptr);
         stanli_sample_report_init(nullptr);
         stanli_metric_opts_init(nullptr);
         stanli_adapt_opts_init(nullptr);
         stanli_model_threading_info_init(nullptr);
         stanli_model_get_threading_info(nullptr, nullptr);
         stanli_optimize_opts_init(nullptr);
         stanli_fixed_param_opts_init(nullptr);
         stanli_laplace_opts_init(nullptr);
         stanli_pathfinder_opts_init(nullptr);
         stanli_variational_opts_init(nullptr);
         char err[256] = "";
         return stanli_sample_opts_check(nullptr, err, sizeof err) != 0 &&
                stanli_sample_check(nullptr, nullptr, err, sizeof err) != 0 &&
                stanli_adapt_opts_check(nullptr, err, sizeof err) != 0 &&
                stanli_pathfinder_init_opts_check(nullptr, err, sizeof err) !=
                    0 &&
                stanli_optimize_opts_check(nullptr, err, sizeof err) != 0 &&
                stanli_fixed_param_opts_check(nullptr, err, sizeof err) != 0 &&
                stanli_laplace_opts_check(nullptr, err, sizeof err) != 0 &&
                stanli_pathfinder_opts_check(nullptr, err, sizeof err) != 0 &&
                stanli_variational_opts_check(nullptr, err, sizeof err) != 0 &&
                stanli_n_stored_draws(nullptr) == 0 &&
                stanli_fixed_param_n_draws(nullptr) == 0 &&
                stanli_pathfinder_max_draws(nullptr) == 0;
       }},
      {"entry points(null model/opts/buffers)",
       [] {
         char err[256] = "";
         double lp = 0.0;
         stanli_string_free(nullptr);
         stanli_message_queue_free(nullptr);
         stanli_parfor_dispatch_counts(nullptr, nullptr, nullptr, nullptr);
         return stanli_message_queue_take(nullptr) == nullptr &&
                stanli_model_bridgestan_data(nullptr, nullptr, nullptr, nullptr,
                                             err, sizeof err) == nullptr &&
                stanli_unconstrain_inits(nullptr, nullptr, nullptr, 0, nullptr,
                                         0, err, sizeof err) != 0 &&
                stanli_model_whiten(nullptr, nullptr, 0, nullptr, nullptr,
                                    nullptr, nullptr, 0, 0, nullptr, nullptr,
                                    nullptr, err, sizeof err) == nullptr &&
                stanli_resolve_latent_indices(nullptr, 0, nullptr, nullptr,
                                              nullptr, err, sizeof err) != 0 &&
                stanli_laplace_whiten(nullptr, nullptr, 0, nullptr, nullptr,
                                      nullptr, err, sizeof err) == nullptr &&
                stanli_grad(nullptr, nullptr, 1, &lp, nullptr, err,
                            sizeof err) != STANLI_EVAL_OK &&
                stanli_log_prob_batch(nullptr, nullptr, 0, 1, 1, nullptr,
                                      nullptr, err, sizeof err) != 0 &&
                stanli_hessian(nullptr, nullptr, nullptr, nullptr, nullptr,
                               nullptr, err, sizeof err) != 0 &&
                stanli_sample(nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, nullptr, nullptr, nullptr, err,
                              sizeof err) != 0 &&
                stanli_sample_walnuts(nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, nullptr, err,
                                      sizeof err) != 0 &&
                stanli_pathfinder_inits(nullptr, 1, 1, 1, nullptr, nullptr,
                                        nullptr, err, sizeof err) != 0 &&
                stanli_pathfinder_mean(nullptr, 1, 1, 1, nullptr, nullptr, err,
                                       sizeof err) != 0 &&
                stanli_summary_stats(nullptr, 1, 1, 1, nullptr) != 0 &&
                stanli_ebfmi(nullptr, 1, 1, nullptr) != 0 &&
                stanli_format_summary(nullptr, nullptr, 1, nullptr, 0) == 0 &&
                stanli_sampling_warnings(nullptr, nullptr, nullptr, nullptr,
                                         0) == 0 &&
                stanli_diagnose_report(nullptr, 1, 1, 1, nullptr, nullptr, 10,
                                       nullptr, nullptr, nullptr, 0) == 0 &&
                stanli_optimize(nullptr, nullptr, nullptr, nullptr, nullptr,
                                nullptr, err, sizeof err) != 0 &&
                stanli_fixed_param(nullptr, nullptr, nullptr, nullptr, nullptr,
                                   err, sizeof err) != 0 &&
                stanli_laplace_sample(nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, nullptr, err,
                                      sizeof err) != 0 &&
                stanli_pathfinder(nullptr, nullptr, nullptr, nullptr, nullptr,
                                  nullptr, nullptr, nullptr, nullptr, err,
                                  sizeof err) != 0 &&
                stanli_variational(nullptr, nullptr, nullptr, nullptr, nullptr,
                                   nullptr, nullptr, err, sizeof err) != 0 &&
                stanli_mir_has_transformed_data_rng(nullptr, err, sizeof err) <
                    0 &&
                stanli_wa_row(nullptr, nullptr, nullptr) != 0 &&
                stanli_constrain(nullptr, nullptr, nullptr) != 0;
       }},
  };
  for (const NullCase& tc : kCases) {
    expect_true(tc.name, tc.check());
  }
}

static void test_accelerated_kernels_api() {
  const int first = stanli_accelerated_kernels();
  const int second = stanli_accelerated_kernels();
  expect_true("stanli_accelerated_kernels returns boolean 0 or 1",
              first == 0 || first == 1);
  expect_true("stanli_accelerated_kernels is deterministic", first == second);
}

static void test_zero_column_gq_executes() {
  if (!stanli_has_embedded_stanc()) return;
  stanli_model* m = from_stan(
      "model {}\n"
      "generated quantities {\n"
      "  reject(\"GQ_ZERO_COL_REJECT\");\n"
      "}\n");
  if (m == nullptr) return;
  expect_true("zero-column GQ model has 0 output columns",
              stanli_n_output_columns(m) == 0);
  stanli_fixed_param_opts opts;
  stanli_fixed_param_opts_init(&opts);
  opts.chains = 1;
  opts.samples = 1;
  std::string logs;
  stanli_run_callbacks cb;
  stanli_run_callbacks_init(&cb);
  cb.log = [](int32_t, const char* text, void* user) {
    if (text != nullptr) static_cast<std::string*>(user)->append(text);
  };
  cb.log_user = &logs;
  char err[8192]{};
  const int rc =
      stanli_fixed_param(m, &opts, nullptr, nullptr, &cb, err, sizeof err);
  expect_true(std::string("zero-column GQ reject ran; rc=") +
                  std::to_string(rc) + " logs=" + logs + " err=" + err,
              rc == 0 && logs.find("GQ_ZERO_COL_REJECT") != std::string::npos);
  stanli_model_free(m);
}

static void test_capi_invalid_struct_size_and_checks() {
  char err[256]{};
  stanli_model_opts mo{};
  mo.struct_size = 1;
  expect_true(
      "invalid model_opts struct_size fails cleanly",
      stanli_model_new_with_opts("", "{}", &mo, err, sizeof err) == nullptr &&
          std::string(err).find("stanli_model_opts") != std::string::npos);
  stanli_sample_opts so;
  stanli_sample_opts_init(&so);
  so.chains = 0;
  err[0] = '\0';
  expect_true("sample_opts_check catches chains=0",
              stanli_sample_opts_check(&so, err, sizeof err) != 0 &&
                  std::string(err).find("chains") != std::string::npos);
  stanli_sample_opts_init(&so);
  stanli_metric_opts metric;
  stanli_metric_opts_init(&metric);
  metric.metric = 99;
  err[0] = '\0';
  expect_true("sample_check catches bad metric",
              stanli_sample_check(&so, &metric, err, sizeof err) != 0 &&
                  std::string(err).find("metric") != std::string::npos);
}

int main() {
  if (!embedded_stanc_matches_build() || !thread_safety_matches_build())
    return 1;
  test_output_columns();
  test_single_chain_arguments();
  test_models_on_separate_threads();
  test_evaluation_on_new_threads();
  test_init_retries_only_rejections();
  test_out_of_range_accessors();
  test_grad_messages();
  test_log_prob_batch();
  test_branch_sized_locals();
  test_shared_write_array_executor();
  test_sampled_write_array_rows_match_draws();
  test_build_id_names_the_abi();
  test_variables_and_layouts();
  test_sample_setup_error();
  test_inf_exponent_rejected();
  test_bridgestan_data();
  test_model_bridgestan_data_roundtrip();
  test_named_source_and_warnings();
  test_tuple_names();
  test_bridgestan_constrain_skips_blocks();
  test_tuple_array_parameters();
  test_one_tuple_calls_and_effects();
  test_tuple_array_rng_order();
  test_tuple_eval_order_pre_and_index();
  test_tuple_projection_preserves_errors();
  test_include_error_no_fd_leak();
  test_declaration_annotations();
  test_parallel_blas_option();
  test_source_include_paths();
  test_reduce_sum_threads();
  test_threads_per_chain_auto();
  test_row_split_threads();
  test_transformed_data_seed();
  expect_interpreter_policy("tests/fixtures/wanames.mir");
  expect_interpreter_policy("tests/fixtures/wa_literal_write.mir");
  expect_write_array_refused("tests/fixtures/interp_fallback_region.mir",
                             "v is given containers of different sizes");
  expect_callback_refused("tests/fixtures/interp_fallback_ode.mir",
                          "the ODE right-hand side rhs",
                          "v is given containers of different sizes");
  test_rejecting_write_array_loads();
  expect_unconstrain_inits_round_trip();
  expect_init_shapes_follow_cmdstan();
  expect_unconstrain_inits_partial();
  expect_scalar_init_for_length_one();
  expect_unit_extent_inits();
  expect_data_declarations();
  expect_compile_for_model_prunes_functions();
  expect_parameter_declarations();
  expect_complex_data_declarations();
  expect_callback_print_each_evaluation();
  test_csr_extract_effect_order();
  test_udf_concrete_extent_in_td();
  expect_parameterless_unconstrain();
  expect_parameterless_sampling();
  expect_whiten_width_overflow_refused();

  expect_names("tests/fixtures/wanames.mir", "{}",
               {
                   "s",
                   "v.1",
                   "M.1.1",
                   "M.2.1",
                   "M.1.2",
                   "M.2.2",
                   "M.1.3",
                   "M.2.3",
               },
               {}, {}, 8);

  // Arrays are outer-major, while each matrix element is column-major.
  // This is the shape a flat "name.1 ... name.N" policy cannot represent.
  expect_names(
      "tests/fixtures/amatwa.mir", slurp("tests/fixtures/amatwa.json"),
      {"m.1.1.1", "m.2.1.1", "m.1.2.1", "m.2.2.1", "m.1.1.2", "m.2.1.2",
       "m.1.2.2", "m.2.2.2", "m.1.1.3", "m.2.1.3", "m.1.2.3", "m.2.2.3"},
      {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
      {0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11});

  // Generated Stan reads nested scalar arrays outer-first from q, while
  // constrained output is first-index-fast. The two orders are deliberately
  // different for this non-square declaration.
  expect_names("tests/fixtures/viewa_scalar_column.mir", "{}",
               {"a.1.1", "a.2.1", "a.1.2", "a.2.2", "a.1.3", "a.2.3"},
               {1, 2, 3, 4, 5, 6}, {1, 4, 2, 5, 3, 6});

  expect_invalid_data_rejected();
  expect_runtime_bound_rejected();
  expect_compiled_scalar_rng();
  expect_transposed_data_rejected();
  expect_pathfinder();
  expect_sampling_progress();
  expect_sampling_progress_counts();
  expect_inits_run_in_parallel();
  expect_interruptible_sampling();
  expect_in_worker_write_array();
  expect_metric_options();
  expect_resume();
  expect_sampling_messages();
  expect_captured_messages();
  expect_scoped_message_queues();
  expect_sampling_warnings_api();
  expect_streaming_stats();
  expect_walnuts_chain_and_stats();
  expect_walnuts_values_and_poll();
  expect_walnuts_parallel_chains();
  expect_sample_options_validated();
  expect_summary_stats();
  expect_diagnose_text();
  expect_null_and_worker_safety();
  test_unconstrain_sizes();
  test_unconstrain_ternary();
  test_categorical_logit_glm_no_covariates();
  test_n_stored_draws_overflow();
  test_cran_limit_cores_parser();
  test_abi9_struct_size_has_print_and_grad();
  test_capi_null_handle_matrix();
  test_accelerated_kernels_api();
  test_zero_column_gq_executes();
  test_capi_invalid_struct_size_and_checks();

  if (failures == 0) std::printf("test_capi OK\n");
  return failures == 0 ? 0 : 1;
}
