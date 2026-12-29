// stanli_check: compile model.stan + data.json and evaluate log_prob +
// gradient at a deterministic unconstrained point. Machine-readable output:
//   OK <lp> <g0> <g1> ...        on success
//   COMPILE_FAIL <first line of error>
//   EVAL_FAIL <what>       only when evaluation THREW, the message joined
//                          onto one line; a nonfinite lp or gradient is
//                          printed as a value, matching ref_driver.cpp so
//                          the two can be compared
// Used by tools/corpus.py to build the coverage scoreboard, and by the
// reference harness to compare against CmdStan at the same point.
//
// --points N,N,... evaluates several points after one compile. What the
// model prints in transformed data comes once, before the first point. Each
// point's lines follow a `POINT k` line and are exactly what `--point k`
// prints after that. Both join an EVAL_FAIL or WANAMES FAIL message onto one
// line (check_protocol.hpp one_line), so that no line of a message can read
// as a protocol line. Every point runs inside its own try/catch,
// starts from the same parameter vector and write_array RNG seed as a
// separate run, and gets its own status record, so a point that throws does
// not hide the next one. The exit status is 0 once the model compiled; read
// the per-point results.
//
// --status-json PATH is the machine-readable JSON-lines result protocol:
// one record per line, flushed as written (a "compile" record, then a
// "point" record per evaluated point carrying lp_grad and wa values). When
// --status-json is given, stdout is kept strictly for model print() output
// (and stderr holds human-readable notes). tools/check_status.py documents
// and reads the records. Without --status-json, stdout carries a concise
// human-readable summary (OK / COMPILE_FAIL / EVAL_FAIL / WANAMES / WAVALS).
//
// The model is compiled by the embedded stanc3 pipeline, the same one
// stanli_run and the language packages use. A build without the embedded
// object runs that pipeline's executable, stanli-compile, found beside this
// binary or on PATH. Two explicit alternatives, mutually exclusive:
//   --stanli-compile P  run the stanli-compile at P
//   --mir P             read portable MIR from P, keeping model.stan as the
//                       report/ledger identity
// --passes SPEC runs the given stanc3 passes instead of the shipping ones
// (stanli-compile --passes: none, o1, or a comma-separated list).
//
// stanli_check --emit-mir model.stan [--passes SPEC] prints the model's
// portable MIR, with every function kept, and exits. The MIR test fixtures
// are made this way.
//
// --jit-bits compiles the model once (stanc3 + StanLIR + STANLI_VERIFY_IR)
// and evaluates both forced-JIT (STANLI_JIT_FORCE=1, STANLI_JIT_STATS=1) and
// interpreter (STANLI_DISABLE_JIT=1), printing one JSON line with "jit" and
// "interp" results. On POSIX both engines run in forked children sharing the
// already-compiled StanLirProgram before any Executor populates native_code
// or registers JIT totals.
//
// --batch runs a persistent line-delimited JSON worker reusing the embedded
// stanc3 runtime across models. Each request line yields one response line
// with captured stdout, stderr, returncode, and status_jsonl (or "jit" and
// "interp" sub-objects when "jit_bits" is true).
//
// Two other modes, both stanli-against-itself rather than stanli against
// CmdStan (tests/cross_path.hpp has the full account):
//   --paths   which engines this model reaches -- write_array mode, ODE
//             mode
//   --cross   the cross-path agreement matrix: recompile once per engine
//             configuration and demand the answers agree bitwise
#include "../tests/cross_path.hpp"
#include "check_protocol.hpp"

#include <stanli/builtin_registry.hpp>
#include <stanli/ablate_pass.hpp>
#include <stanli/compile.hpp>
#include <stanli/large_stack.hpp>
#include <stanli/rng_draw.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include "stanc_embedded.hpp"
#include "stanc_process.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif
#endif

using stanli::check_protocol::build_once;
using stanli::check_protocol::eval_point;
using stanli::check_protocol::format_real;
using stanli::check_protocol::one_line;
using stanli::check_protocol::parse_points;
using Json = stanli::json::Value;

// The JSON-lines status file. Every record is flushed when written, so a
// run that crashes keeps the records it finished.
class StatusFile {
 public:
  void open(const std::string& path) {
    close();
    file_ = std::fopen(path.c_str(), "w");
    if (!file_) throw std::runtime_error("cannot write status file " + path);
  }
  void adopt(std::FILE* file) {
    close();
    file_ = file;
    if (!file_) throw std::runtime_error("cannot open status stream");
  }
  void close() {
    if (file_) {
      std::fclose(file_);
      file_ = nullptr;
    }
  }
  bool is_open() const { return file_ != nullptr; }
  void write(const Json& record) {
    if (!file_) return;
    // dump() replaces any byte of a message that is not UTF-8.
    const std::string line = record.dump();
    std::fprintf(file_, "%s\n", line.c_str());
    std::fflush(file_);
  }
  ~StatusFile() { close(); }

 private:
  std::FILE* file_ = nullptr;
};

// The C++ type of a failure, which is what says whether it is Stan Math
// rejecting a value or stanli lacking a feature. A rejection the compiler
// found early reports the class Stan Math would have thrown.
static const char* error_kind(const std::exception& e) {
  if (const auto* r = dynamic_cast<const stanli::StanMathCompileError*>(&e)) {
    switch (r->error) {
      case stanli::MessageError::Domain:
        return "domain_error";
      case stanli::MessageError::InvalidArgument:
        return "invalid_argument";
      case stanli::MessageError::OutOfRange:
        return "out_of_range";
      case stanli::MessageError::Runtime:
        return "runtime_error";
    }
  }
  if (dynamic_cast<const stanli::mir::MirError*>(&e)) return "mir_error";
  if (dynamic_cast<const stanli::CompileError*>(&e)) return "compile_error";
  if (dynamic_cast<const stanli::tooling::CompileError*>(&e))
    return "compile_error";
  if (dynamic_cast<const std::domain_error*>(&e)) return "domain_error";
  if (dynamic_cast<const std::out_of_range*>(&e)) return "out_of_range";
  if (dynamic_cast<const std::invalid_argument*>(&e)) return "invalid_argument";
  return "runtime_error";
}

static Json failure(const char* stage, const std::exception& e) {
  return {{"record", "compile"},
          {"ok", false},
          {"stage", stage},
          {"error", error_kind(e)},
          {"message", e.what()}};
}

// MSVC's printf writes NaN as -nan(ind), which no reader parses.
static void print_real(double x) { std::printf(" %s", format_real(x).c_str()); }

static std::string read_mir(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open MIR file " + path);
  std::ostringstream contents;
  contents << file.rdbuf();
  if (file.bad()) throw std::runtime_error("cannot read MIR file " + path);
  return contents.str();
}

static std::string compile_source_capture(const std::string& compiler,
                                          const std::string& model,
                                          const std::string& passes,
                                          bool model_only,
                                          std::string* warnings_out) {
  stanli::StancResult result;
  if (!compiler.empty()) {
    result = stanli::tooling::run_portable_compiler(compiler, model, passes,
                                                    model_only);
  } else {
#ifdef STANLI_EMBED_STANC
    result = stanli::tooling::embedded_stanc(model, passes, model_only);
#else
    const std::string found = stanli::tooling::find_portable_compiler(
        stanli::tooling::executable_directory());
    if (found.empty())
      throw std::runtime_error(
          "this build does not embed stanc3 and no stanli-compile is beside "
          "the executable or on PATH; pass --stanli-compile PATH");
    result = stanli::tooling::run_portable_compiler(found, model, passes,
                                                    model_only);
#endif
  }
  for (const auto& w : result.warnings) {
    if (warnings_out) {
      *warnings_out += w;
      warnings_out->push_back('\n');
    } else {
      std::fprintf(stderr, "%s\n", w.c_str());
    }
  }
  if (!result.mir) {
    std::string message = result.error;
    while (!message.empty() && message.back() == '\n') message.pop_back();
    throw stanli::tooling::CompileError(message);
  }
  return *result.mir;
}

static int eval_compiled_model(stanli::CompiledModel& cm,
                               const std::vector<int>& points, int variant,
                               bool wa_values, bool columns_only,
                               StatusFile& status) {
  {
    Json wa = {{"section", "none"}};
    if (cm.write_array) {
      wa = {{"section", "graph"},
            {"columns", cm.write_array->columns.size()},
            {"truncated", cm.write_array->truncated
                              ? Json(*cm.write_array->truncated)
                              : Json()}};
    }
    status.write({{"record", "compile"},
                  {"ok", true},
                  {"has_propto", cm.has_propto},
                  {"write_array", wa}});
  }

  // --columns: the CSV header the write_array graph would write, for
  // comparison against CmdStan's (verify_refs.py --wa-headers).
  if (columns_only) {
    if (!cm.write_array || cm.write_array->columns.empty()) {
      std::printf("NO_COLUMNS %s\n", !cm.write_array
                                         ? "no generate_quantities section"
                                     : cm.write_array->truncated
                                         ? cm.write_array->truncated->c_str()
                                         : "write_array has no columns");
      return 1;
    }
    std::string h;
    for (const auto& n :
         stanli::CompiledModel::csv_names(cm.write_array->columns)) {
      if (!h.empty()) h += ',';
      h += n;
    }
    std::printf("%s\n", h.c_str());
    return 0;
  }

  // Under --points the executors are built once, at the first point, and
  // reused (check_protocol.hpp build_once: a build that threw rethrows the
  // same exception at every later point). An error message is printed on
  // one line under --point too, so a line of it cannot read as a result.
  std::unique_ptr<stanli::Executor> ex_store, wex_store;
  std::exception_ptr ex_error, wex_error;
  auto eval_at = [&](int k) -> int {
    const auto msg = [](const std::string& s) { return one_line(s); };
    Json record = {{"record", "point"}, {"point", k}};
    try {
      stanli::Executor& ex = build_once(&ex_store, &ex_error, [&] {
        return std::make_unique<stanli::Executor>(std::move(cm.program));
      });
      const int64_t n = ex.n_params();
      for (int64_t i = 0; i < n; ++i) ex.params_data()[i] = eval_point(i, k);
      std::vector<double> grad(n, 0.0);
      const double lp = ex.gradient(grad.data());
      // A nonfinite value is reported, not refused. ref_driver.cpp -- the
      // CmdStan side of every comparison -- prints whatever log_prob
      // returned, and the comparisons are all nonfinite-safe (pair_dev in
      // verify_refs.py: the same infinity on both sides is agreement, one
      // side alone is an infinite deviation). Refusing here made the two
      // drivers asymmetric, so the oracle could never confirm agreement at
      // -inf and reported a real disagreement as a run failure instead of a
      // mismatch. bernoulli_lccdf(1 | theta) is log(0) by definition and
      // both engines return -inf with a zero gradient; that is a pass.
      //
      // The diagnostic value of noticing goes to stderr, where it does not
      // disturb the machine-readable contract on stdout.
      int n_bad = 0;
      for (double g : grad)
        if (!std::isfinite(g)) ++n_bad;
      if (!std::isfinite(lp) || n_bad > 0)
        std::fprintf(stderr, "stanli_check: nonfinite lp=%d gradients=%d\n",
                     std::isfinite(lp) ? 0 : 1, n_bad);

      // The write_array graph, exercised at the same point. The outcome goes
      // in the point's status record, which verify_refs.py --wa-report reads
      // to say how many models get their transformed parameters and
      // generated quantities.
      const auto wa_failed = [&](const std::exception& we) {
        record["write_array"] = {
            {"ok", false}, {"error", error_kind(we)}, {"message", we.what()}};
        if (wa_values && !status.is_open())
          std::printf("WANAMES FAIL %s\nWAVALS FAIL\n", msg(we.what()).c_str());
      };
      const auto wa_done = [&](size_t columns, int64_t values, int64_t bad) {
        record["write_array"] = {{"ok", true},
                                 {"columns", columns},
                                 {"values", values},
                                 {"nonfinite", bad}};
        std::fprintf(stderr,
                     "write_array: %zu columns, %lld values, %lld nonfinite\n",
                     columns, (long long)values, (long long)bad);
      };
      if (!cm.write_array) {
        std::fprintf(stderr, "write_array: no section\n");
      } else if (cm.write_array->truncated) {
        // The section could not be lowered; every point reports why, as
        // the unsupported construct it is.
        try {
          cm.write_array->require();
        } catch (const stanli::CompileError& we) {
          std::fprintf(stderr, "write_array refused: %s\n", we.what());
          wa_failed(we);
        }
      } else if (cm.write_array->columns.empty()) {
        std::fprintf(stderr, "write_array: no columns\n");
      } else {
        try {
          stanli::Executor& wex = build_once(&wex_store, &wex_error, [&] {
            return std::make_unique<stanli::Executor>(
                std::move(cm.write_array->program));
          });
          for (int64_t i = 0; i < wex.n_params(); ++i)
            wex.params_data()[i] = eval_point(i, k);
          stanli::WaRng rng(1234);
          wex.run_forward_only(stanli::EvalState{&rng});
          int64_t width = 0, bad = 0;
          for (const auto& c : cm.write_array->columns) {
            const double* p = wex.value_ptr(c.slot);
            for (int64_t i = 0; i < c.len; ++i, ++width)
              if (!std::isfinite(p[i])) ++bad;
          }
          wa_done(cm.write_array->columns.size(), width, bad);
          if (wa_values) {
            const auto names =
                stanli::CompiledModel::csv_names(cm.write_array->columns);
            Json::Array wa_names_json;
            wa_names_json.reserve(names.size());
            for (const auto& nm : names) wa_names_json.emplace_back(nm);
            Json::Array wa_vals_json;
            wa_vals_json.reserve(static_cast<size_t>(width));
            for (const auto& c : cm.write_array->columns) {
              const double* p = wex.value_ptr(c.slot);
              for (int64_t i = 0; i < c.len; ++i)
                wa_vals_json.emplace_back(format_real(p[i]));
            }
            record["wa"] = {{"names", std::move(wa_names_json)},
                            {"values", std::move(wa_vals_json)}};
            if (!status.is_open()) {
              std::string joined;
              for (const auto& nm : names) {
                if (!joined.empty()) joined += ',';
                joined += nm;
              }
              std::printf("WANAMES %s\nWAVALS", joined.c_str());
              for (const auto& c : cm.write_array->columns) {
                const double* p = wex.value_ptr(c.slot);
                for (int64_t i = 0; i < c.len; ++i) print_real(p[i]);
              }
              std::printf("\n");
            }
          }
        } catch (const std::exception& we) {
          std::fprintf(stderr, "write_array graph threw: %s\n", we.what());
          wa_failed(we);
        }
      }
      Json::Array lp_grad;
      lp_grad.reserve(static_cast<size_t>(n) + 1);
      lp_grad.emplace_back(format_real(lp));
      for (double g : grad) lp_grad.emplace_back(format_real(g));
      record["lp_grad"] = std::move(lp_grad);
      record["ok"] = true;
      if (!status.is_open()) {
        std::printf("OK");
        print_real(lp);
        for (double g : grad) print_real(g);
        std::printf("\n");
      }
      status.write(record);
    } catch (const std::exception& e) {
      if (!status.is_open())
        std::printf("EVAL_FAIL %s\n", msg(e.what()).c_str());
      record["ok"] = false;
      record["error"] = error_kind(e);
      record["message"] = e.what();
      status.write(record);
      return 1;
    }
    return 0;
  };

  if (points.empty()) return eval_at(variant);
  for (int k : points) {
    if (!status.is_open()) std::printf("POINT %d\n", k);
    eval_at(k);
    std::fflush(stdout);
  }
  return 0;
}

struct RunOutput {
  int returncode = 0;
  std::string out;
  std::string err;
  std::string status_jsonl;

  Json to_json() const {
    return {{"returncode", returncode},
            {"stdout", out},
            {"stderr", err},
            {"status_jsonl", status_jsonl}};
  }
};

struct JitBitsOutput {
  RunOutput jit;
  RunOutput interp;

  Json to_json() const {
    return {{"jit", jit.to_json()}, {"interp", interp.to_json()}};
  }
};

static RunOutput stanc_failure_output(const std::string& stanc_err,
                                      const std::exception& e) {
  RunOutput r;
  r.returncode = 1;
  r.err = stanc_err + e.what() + "\n";
  r.status_jsonl = failure("stanc", e).dump() + "\n";
  return r;
}

static bool read_line_unbounded(std::FILE* fp, std::string* line) {
  line->clear();
  char buf[4096];
  while (std::fgets(buf, sizeof(buf), fp)) {
    line->append(buf);
    if (!line->empty() && line->back() == '\n') {
      line->pop_back();
      if (!line->empty() && line->back() == '\r') line->pop_back();
      return true;
    }
  }
  return !line->empty();
}

static void apply_env_json_impl(
    const Json& req, std::vector<std::pair<std::string, std::string>>* set_out,
    std::vector<std::string>* unset_out) {
  const auto dumped = req.dump();
  // Read optional "env" object safely by checking whether the key exists.
  stanli_rapidjson::Document doc;
  doc.Parse(dumped.c_str(), dumped.size());
  if (!doc.IsObject()) return;
  auto it = doc.FindMember("env");
  if (it == doc.MemberEnd() || !it->value.IsObject()) return;
  for (auto m = it->value.MemberBegin(); m != it->value.MemberEnd(); ++m) {
    const std::string k(m->name.GetString(), m->name.GetStringLength());
    if (m->value.IsNull())
      unset_out->push_back(k);
    else if (m->value.IsString())
      set_out->emplace_back(
          k, std::string(m->value.GetString(), m->value.GetStringLength()));
  }
}

static bool json_has_key(const std::string& raw, const char* key) {
  stanli_rapidjson::Document doc;
  doc.Parse(raw.c_str(), raw.size());
  return doc.IsObject() && doc.HasMember(key) && !doc[key].IsNull();
}

#ifndef _WIN32

class TempFd {
 public:
  TempFd() { open(); }
  TempFd(const TempFd&) = delete;
  TempFd& operator=(const TempFd&) = delete;
  ~TempFd() {
    if (fd_ >= 0) ::close(fd_);
  }
  int fd() const { return fd_; }
  void reset() {
    if (::ftruncate(fd_, 0) != 0 || ::lseek(fd_, 0, SEEK_SET) < 0)
      throw std::runtime_error("cannot reset temporary capture file");
  }
  void write_all(const std::string& data) {
    const char* p = data.data();
    size_t left = data.size();
    while (left > 0) {
      const ssize_t n = ::write(fd_, p, left);
      if (n < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error("cannot write temporary capture file");
      }
      p += n;
      left -= static_cast<size_t>(n);
    }
  }
  std::string read_all() const {
    if (::lseek(fd_, 0, SEEK_SET) < 0) return {};
    std::string out;
    char buf[16384];
    for (;;) {
      const ssize_t n = ::read(fd_, buf, sizeof(buf));
      if (n < 0) {
        if (errno == EINTR) continue;
        break;
      }
      if (n == 0) break;
      out.append(buf, static_cast<size_t>(n));
    }
    return out;
  }

 private:
  void open() {
    const char* tmpdir = std::getenv("TMPDIR");
    std::string tmpl = (tmpdir && *tmpdir) ? std::string(tmpdir) : "/tmp";
    if (tmpl.back() != '/') tmpl.push_back('/');
    tmpl += "stanli_check_XXXXXX";
    fd_ = ::mkstemp(tmpl.data());
    if (fd_ < 0)
      throw std::runtime_error("cannot create temporary capture file");
    ::unlink(tmpl.c_str());
  }
  int fd_ = -1;
};

static void redirect_stdio_fds(int out_fd, int err_fd) {
  const int devnull = ::open("/dev/null", O_RDONLY);
  if (devnull >= 0) {
    ::dup2(devnull, STDIN_FILENO);
    if (devnull > STDERR_FILENO) ::close(devnull);
  }
  ::dup2(out_fd, STDOUT_FILENO);
  ::dup2(err_fd, STDERR_FILENO);
}

static volatile sig_atomic_t g_active_child = -1;
static volatile sig_atomic_t g_child_kill_sig = SIGTERM;

static void forward_term_signal(int sig) {
  const pid_t child = static_cast<pid_t>(g_active_child);
  if (child > 0) ::kill(child, static_cast<int>(g_child_kill_sig));
  ::_exit(128 + sig);
}

static void install_child_forwarders(int kill_sig) {
  g_child_kill_sig = static_cast<sig_atomic_t>(kill_sig);
  struct sigaction sa{};
  sa.sa_handler = forward_term_signal;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  ::sigaction(SIGTERM, &sa, nullptr);
  ::sigaction(SIGINT, &sa, nullptr);
}

static void restore_default_term_signals() {
  struct sigaction sa{};
  sa.sa_handler = SIG_DFL;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  ::sigaction(SIGTERM, &sa, nullptr);
  ::sigaction(SIGINT, &sa, nullptr);
}

class SignalMaskGuard {
 public:
  SignalMaskGuard() {
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGTERM);
    sigaddset(&set, SIGINT);
    active_ = (::sigprocmask(SIG_BLOCK, &set, &old_) == 0);
  }
  SignalMaskGuard(const SignalMaskGuard&) = delete;
  SignalMaskGuard& operator=(const SignalMaskGuard&) = delete;
  ~SignalMaskGuard() { restore(); }
  void restore() {
    if (active_) {
      ::sigprocmask(SIG_SETMASK, &old_, nullptr);
      active_ = false;
    }
  }

 private:
  sigset_t old_{};
  bool active_ = false;
};

static void die_with_parent(pid_t parent_pid) {
#ifdef __linux__
  if (::prctl(PR_SET_PDEATHSIG, SIGKILL) == 0 && ::getppid() != parent_pid)
    ::_exit(128 + SIGKILL);
#else
  (void)parent_pid;
#endif
}

static int wait_child_status(pid_t pid) {
  g_active_child = static_cast<sig_atomic_t>(pid);
  int st = 0;
  while (::waitpid(pid, &st, 0) < 0) {
    if (errno == EINTR) continue;
    g_active_child = -1;
    return 1;
  }
  g_active_child = -1;
  if (WIFEXITED(st)) return WEXITSTATUS(st);
  if (WIFSIGNALED(st)) return -WTERMSIG(st);
  return 1;
}

static void set_jit_env_posix(bool is_jit) {
  if (is_jit) {
    ::setenv("STANLI_JIT_FORCE", "1", 1);
    ::setenv("STANLI_JIT_STATS", "1", 1);
    ::unsetenv("STANLI_DISABLE_JIT");
  } else {
    ::setenv("STANLI_DISABLE_JIT", "1", 1);
    ::unsetenv("STANLI_JIT_FORCE");
    ::unsetenv("STANLI_JIT_STATS");
  }
}

static void apply_env_posix(
    const std::vector<std::pair<std::string, std::string>>& sets,
    const std::vector<std::string>& unsets) {
  for (const auto& k : unsets) ::unsetenv(k.c_str());
  for (const auto& [k, v] : sets) ::setenv(k.c_str(), v.c_str(), 1);
}

static int run_eval_child_posix(stanli::CompiledModel& cm,
                                const std::vector<int>& points, int variant,
                                bool wa_values, bool is_jit, TempFd& out,
                                TempFd& err, TempFd& st,
                                int close_extra_fd = -1) {
  out.reset();
  err.reset();
  st.reset();
  std::fflush(nullptr);
  const pid_t parent_pid = ::getpid();
  SignalMaskGuard mask_guard;
  const pid_t pid = ::fork();
  if (pid < 0) {
    mask_guard.restore();
    err.write_all("stanli_check: fork() failed\n");
    return 1;
  }
  if (pid == 0) {
    die_with_parent(parent_pid);
    restore_default_term_signals();
    mask_guard.restore();
    if (close_extra_fd >= 0) ::close(close_extra_fd);
    set_jit_env_posix(is_jit);
    redirect_stdio_fds(out.fd(), err.fd());
    int rc = 1;
    try {
      const int dup_fd = ::dup(st.fd());
      if (dup_fd < 0) throw std::runtime_error("dup(status fd) failed");
      std::FILE* fp = ::fdopen(dup_fd, "w");
      if (!fp) {
        ::close(dup_fd);
        throw std::runtime_error("fdopen(status fd) failed");
      }
      StatusFile status;
      status.adopt(fp);
      rc = eval_compiled_model(cm, points, variant, wa_values,
                               /*columns_only=*/false, status);
      status.close();
    } catch (const std::exception& e) {
      std::fprintf(stderr, "stanli_check: %s\n", e.what());
      rc = 1;
    }
    std::fflush(nullptr);
    if (is_jit) {
      // Runs atexit(print_totals) so STANLI_JIT_STATS emits the summary.
      std::exit(rc);
    }
    ::_exit(rc);
  }
  g_active_child = static_cast<sig_atomic_t>(pid);
  mask_guard.restore();
  return wait_child_status(pid);
}

struct BatchFdsPosix {
  TempFd compile_out, compile_err;
  TempFd jit_out, jit_err, jit_st;
  TempFd interp_out, interp_err, interp_st;
};

static RunOutput run_single_forked_posix(
    const std::string& mir, const std::string& data_path,
    const std::string& stanc_err, const std::vector<int>& points, int variant,
    bool wa_values, const stanli::CompileOptions& compile_options,
    const std::vector<std::pair<std::string, std::string>>& env_sets,
    const std::vector<std::string>& env_unsets, BatchFdsPosix& fds,
    int proto_out_fd) {
  fds.jit_out.reset();
  fds.jit_err.reset();
  fds.jit_st.reset();
  std::fflush(nullptr);
  const pid_t parent_pid = ::getpid();
  SignalMaskGuard mask_guard;
  const pid_t pid = ::fork();
  if (pid < 0) {
    mask_guard.restore();
    RunOutput r;
    r.returncode = 1;
    r.err = stanc_err + "stanli_check: fork() failed\n";
    return r;
  }
  if (pid == 0) {
    die_with_parent(parent_pid);
    restore_default_term_signals();
    mask_guard.restore();
    if (proto_out_fd >= 0) ::close(proto_out_fd);
    apply_env_posix(env_sets, env_unsets);
    redirect_stdio_fds(fds.jit_out.fd(), fds.jit_err.fd());
    int rc = 1;
    try {
      const int dup_fd = ::dup(fds.jit_st.fd());
      if (dup_fd < 0) throw std::runtime_error("dup(status fd) failed");
      std::FILE* fp = ::fdopen(dup_fd, "w");
      if (!fp) {
        ::close(dup_fd);
        throw std::runtime_error("fdopen(status fd) failed");
      }
      StatusFile status;
      status.adopt(fp);
      stanli::CompiledModel cm;
      const char* stage = "data";
      try {
        stanli::DataMap data = stanli::DataMap::from_json_file(data_path);
        stage = "model";
        cm = stanli::compile_model(mir, data, 1, compile_options);
      } catch (const std::exception& e) {
        status.write(failure(stage, e));
        std::fprintf(stderr, "%s\n", e.what());
        status.close();
        std::fflush(nullptr);
        ::_exit(1);
      }
      rc = eval_compiled_model(cm, points, variant, wa_values,
                               /*columns_only=*/false, status);
      status.close();
    } catch (const std::exception& e) {
      std::fprintf(stderr, "stanli_check: %s\n", e.what());
      rc = 1;
    }
    std::fflush(nullptr);
    std::exit(rc);
  }
  g_active_child = static_cast<sig_atomic_t>(pid);
  mask_guard.restore();
  RunOutput r;
  r.returncode = wait_child_status(pid);
  r.out = fds.jit_out.read_all();
  r.err = stanc_err + fds.jit_err.read_all();
  r.status_jsonl = fds.jit_st.read_all();
  return r;
}

static JitBitsOutput run_jit_bits_posix(
    const std::string& mir, const std::string& data_path,
    const std::string& stanc_err, const std::vector<int>& points, int variant,
    bool wa_values, const stanli::CompileOptions& compile_options,
    const std::vector<std::pair<std::string, std::string>>& env_sets,
    const std::vector<std::string>& env_unsets, BatchFdsPosix& fds,
    int proto_out_fd) {
  JitBitsOutput out;

  fds.compile_out.reset();
  fds.compile_err.reset();
  fds.jit_out.reset();
  fds.jit_err.reset();
  fds.jit_st.reset();
  fds.interp_out.reset();
  fds.interp_err.reset();
  fds.interp_st.reset();
  int rc_pipe[2] = {-1, -1};
  if (::pipe(rc_pipe) != 0) {
    RunOutput fail;
    fail.returncode = 1;
    fail.err = stanc_err + "stanli_check: pipe() failed\n";
    out.jit = fail;
    out.interp = fail;
    return out;
  }
  std::fflush(nullptr);
  const pid_t parent_pid = ::getpid();
  SignalMaskGuard mask_guard;
  const pid_t pid = ::fork();
  if (pid < 0) {
    mask_guard.restore();
    ::close(rc_pipe[0]);
    ::close(rc_pipe[1]);
    RunOutput fail;
    fail.returncode = 1;
    fail.err = stanc_err + "stanli_check: fork() failed\n";
    out.jit = fail;
    out.interp = fail;
    return out;
  }
  if (pid == 0) {
    die_with_parent(parent_pid);
    g_active_child = -1;
    install_child_forwarders(SIGKILL);
    mask_guard.restore();
    ::close(rc_pipe[0]);
    if (proto_out_fd >= 0) ::close(proto_out_fd);
    apply_env_posix(env_sets, env_unsets);
    redirect_stdio_fds(fds.compile_out.fd(), fds.compile_err.fd());
    int rcs[2] = {1, 1};
    auto send_rcs = [&]() {
      const ssize_t ignored = ::write(rc_pipe[1], rcs, sizeof(rcs));
      (void)ignored;
      ::close(rc_pipe[1]);
    };
    stanli::CompiledModel cm;
    const char* stage = "data";
    try {
      stanli::DataMap data = stanli::DataMap::from_json_file(data_path);
      stage = "model";
      cm = stanli::compile_model(mir, data, 1, compile_options);
    } catch (const std::exception& e) {
      const std::string rec = failure(stage, e).dump() + "\n";
      const std::string msg = std::string(e.what()) + "\n";
      fds.jit_st.write_all(rec);
      fds.interp_st.write_all(rec);
      fds.jit_err.write_all(msg);
      fds.interp_err.write_all(msg);
      send_rcs();
      std::fflush(nullptr);
      ::_exit(1);
    }
    std::fflush(nullptr);
    rcs[0] = run_eval_child_posix(cm, points, variant, wa_values,
                                  /*is_jit=*/true, fds.jit_out, fds.jit_err,
                                  fds.jit_st, rc_pipe[1]);
    rcs[1] = run_eval_child_posix(cm, points, variant, wa_values,
                                  /*is_jit=*/false, fds.interp_out,
                                  fds.interp_err, fds.interp_st, rc_pipe[1]);
    send_rcs();
    std::fflush(nullptr);
    ::_exit(0);
  }
  g_active_child = static_cast<sig_atomic_t>(pid);
  mask_guard.restore();
  ::close(rc_pipe[1]);
  int rcs[2] = {0, 0};
  size_t got = 0;
  char* dst = reinterpret_cast<char*>(rcs);
  while (got < sizeof(rcs)) {
    const ssize_t n = ::read(rc_pipe[0], dst + got, sizeof(rcs) - got);
    if (n < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (n == 0) break;
    got += static_cast<size_t>(n);
  }
  ::close(rc_pipe[0]);
  const int model_rc = wait_child_status(pid);
  const std::string compile_prefix = stanc_err + fds.compile_err.read_all();
  const std::string compile_out = fds.compile_out.read_all();
  if (got != sizeof(rcs)) {
    rcs[0] = model_rc != 0 ? model_rc : 1;
    rcs[1] = model_rc != 0 ? model_rc : 1;
  }
  out.jit.returncode = rcs[0];
  out.jit.out = compile_out + fds.jit_out.read_all();
  out.jit.err = compile_prefix + fds.jit_err.read_all();
  out.jit.status_jsonl = fds.jit_st.read_all();

  out.interp.returncode = rcs[1];
  out.interp.out = compile_out + fds.interp_out.read_all();
  out.interp.err = compile_prefix + fds.interp_err.read_all();
  out.interp.status_jsonl = fds.interp_st.read_all();
  return out;
}

#else

namespace {

std::wstring widen_utf8_win(const std::string& text) {
  if (text.empty()) return {};
  const int size =
      MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(),
                          static_cast<int>(text.size()), nullptr, 0);
  if (size == 0) throw std::runtime_error("MultiByteToWideChar failed");
  std::wstring wide(static_cast<size_t>(size), L'\0');
  if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(),
                          static_cast<int>(text.size()), wide.data(),
                          size) == 0)
    throw std::runtime_error("MultiByteToWideChar failed");
  return wide;
}

std::wstring quote_arg_win(const std::wstring& arg) {
  if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos)
    return arg;
  std::wstring out;
  out.push_back(L'"');
  size_t slashes = 0;
  for (wchar_t c : arg) {
    if (c == L'\\') {
      ++slashes;
    } else if (c == L'"') {
      out.append(slashes * 2 + 1, L'\\');
      out.push_back(L'"');
      slashes = 0;
    } else {
      out.append(slashes, L'\\');
      out.push_back(c);
      slashes = 0;
    }
  }
  out.append(slashes * 2, L'\\');
  out.push_back(L'"');
  return out;
}

std::wstring self_exe_win() {
  std::wstring buf(32768, L'\0');
  const DWORD n =
      GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
  if (n == 0 || n >= buf.size())
    throw std::runtime_error("GetModuleFileNameW failed");
  buf.resize(n);
  return buf;
}

std::filesystem::path unique_temp_path_win(const char* tag) {
  static std::atomic<uint64_t> counter{0};
  return std::filesystem::temp_directory_path() /
         ("stanli_check_" + std::string(tag) + "_" +
          std::to_string(GetCurrentProcessId()) + "_" +
          std::to_string(counter.fetch_add(1)) + ".tmp");
}

std::string read_file_bytes_win(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return {};
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::vector<wchar_t> build_env_block_win(
    const std::vector<std::pair<std::string, std::string>>& sets,
    const std::vector<std::string>& unsets) {
  auto ci_less = [](const std::wstring& a, const std::wstring& b) {
    return _wcsicmp(a.c_str(), b.c_str()) < 0;
  };
  std::map<std::wstring, std::wstring, decltype(ci_less)> env(ci_less);
  LPWCH raw = GetEnvironmentStringsW();
  if (raw) {
    for (const wchar_t* p = raw; *p; p += std::wcslen(p) + 1) {
      const std::wstring entry(p);
      const size_t eq = entry.find(L'=', 1);
      if (eq == std::wstring::npos) continue;
      env[entry.substr(0, eq)] = entry.substr(eq + 1);
    }
    FreeEnvironmentStringsW(raw);
  }
  for (const auto& k : unsets) env.erase(widen_utf8_win(k));
  for (const auto& [k, v] : sets) env[widen_utf8_win(k)] = widen_utf8_win(v);
  std::vector<wchar_t> block;
  for (const auto& [k, v] : env) {
    block.insert(block.end(), k.begin(), k.end());
    block.push_back(L'=');
    block.insert(block.end(), v.begin(), v.end());
    block.push_back(L'\0');
  }
  block.push_back(L'\0');
  return block;
}

RunOutput run_self_mir_win(
    const std::string& model_path, const std::string& data_path,
    const std::filesystem::path& mir_file, const std::string& stanc_err,
    const std::vector<int>& points, int variant, bool wa_values,
    const std::vector<std::pair<std::string, std::string>>& sets,
    const std::vector<std::string>& unsets) {
  const std::wstring exe = self_exe_win();
  const auto out_path = unique_temp_path_win("out");
  const auto err_path = unique_temp_path_win("err");
  const auto st_path = unique_temp_path_win("st");
  struct Cleanup {
    std::filesystem::path a, b, c;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove(a, ec);
      std::filesystem::remove(b, ec);
      std::filesystem::remove(c, ec);
    }
  } cleanup{out_path, err_path, st_path};

  std::vector<std::wstring> args = {exe,
                                    widen_utf8_win(model_path),
                                    widen_utf8_win(data_path),
                                    L"--mir",
                                    mir_file.wstring(),
                                    L"--status-json",
                                    st_path.wstring()};
  if (points.empty()) {
    args.push_back(L"--point");
    args.push_back(std::to_wstring(variant));
  } else {
    std::wstring plist;
    for (size_t i = 0; i < points.size(); ++i) {
      if (i) plist.push_back(L',');
      plist += std::to_wstring(points[i]);
    }
    args.push_back(L"--points");
    args.push_back(plist);
  }
  if (wa_values) args.push_back(L"--wa-values");
  std::wstring cmdline;
  for (size_t i = 0; i < args.size(); ++i) {
    if (i) cmdline.push_back(L' ');
    cmdline += quote_arg_win(args[i]);
  }

  SECURITY_ATTRIBUTES sa{};
  sa.nLength = sizeof(sa);
  sa.bInheritHandle = TRUE;
  HANDLE h_in =
      CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  HANDLE h_out = CreateFileW(out_path.c_str(), GENERIC_WRITE,
                             FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                             CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
  HANDLE h_err = CreateFileW(err_path.c_str(), GENERIC_WRITE,
                             FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                             CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
  STARTUPINFOW si{};
  si.cb = sizeof(si);
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdInput = h_in;
  si.hStdOutput = h_out;
  si.hStdError = h_err;
  PROCESS_INFORMATION pi{};
  std::vector<wchar_t> env_block = build_env_block_win(sets, unsets);
  const BOOL ok = CreateProcessW(exe.c_str(), cmdline.data(), nullptr, nullptr,
                                 TRUE, CREATE_UNICODE_ENVIRONMENT,
                                 env_block.data(), nullptr, &si, &pi);
  if (h_in != INVALID_HANDLE_VALUE) CloseHandle(h_in);
  if (h_out != INVALID_HANDLE_VALUE) CloseHandle(h_out);
  if (h_err != INVALID_HANDLE_VALUE) CloseHandle(h_err);
  RunOutput r;
  if (!ok) {
    r.returncode = 1;
    r.err = stanc_err + "stanli_check: CreateProcessW failed\n";
    return r;
  }
  WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD code = 1;
  GetExitCodeProcess(pi.hProcess, &code);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
  r.returncode = static_cast<int>(code);
  r.out = read_file_bytes_win(out_path);
  r.err = stanc_err + read_file_bytes_win(err_path);
  r.status_jsonl = read_file_bytes_win(st_path);
  return r;
}

}  // namespace

#endif

static int run_batch_mode(const std::string& default_compiler,
                          const std::string& default_passes) {
#ifndef _WIN32
  const int proto_fd = ::dup(STDOUT_FILENO);
  if (proto_fd < 0) {
    std::fprintf(stderr, "stanli_check: dup(stdout) failed\n");
    return 2;
  }
  std::FILE* proto_out = ::fdopen(proto_fd, "w");
  if (!proto_out) {
    ::close(proto_fd);
    std::fprintf(stderr, "stanli_check: fdopen(stdout) failed\n");
    return 2;
  }
  install_child_forwarders(SIGTERM);
  BatchFdsPosix fds;
#else
  std::FILE* proto_out = stdout;
#endif
  auto emit = [&](const Json& resp) {
    const std::string line = resp.dump();
    std::fprintf(proto_out, "%s\n", line.c_str());
    std::fflush(proto_out);
  };

  std::string line;
  while (read_line_unbounded(stdin, &line)) {
    if (line.empty()) continue;
    Json req;
    try {
      req = Json::parse(line);
    } catch (const std::exception& e) {
      emit({{"id", nullptr},
            {"error", std::string("bad request: ") + e.what()}});
      continue;
    }
    Json id_val = nullptr;
    if (json_has_key(line, "id")) id_val = req.at("id");
    try {
      const std::string model = req.at("model").get<std::string>();
      const std::string data_path = req.at("data").get<std::string>();
      const std::string mir_path = req.value<std::string>("mir", "");
      const std::string passes =
          req.value<std::string>("passes", default_passes);
      const std::string compiler =
          req.value<std::string>("compiler", default_compiler);
      const bool wa_values = req.value<bool>("wa_values", false);
      const bool jit_bits = req.value<bool>("jit_bits", false);
      const int variant = req.value<int>("point", 0);
      std::vector<int> points;
      if (json_has_key(line, "points")) {
        const Json& parr = req.at("points");
        for (const Json& p : parr) points.push_back(p.get<int>());
      }
      std::vector<std::pair<std::string, std::string>> env_sets;
      std::vector<std::string> env_unsets;
      apply_env_json_impl(req, &env_sets, &env_unsets);

      std::string stanc_err;
      std::string mir;
      try {
        mir = mir_path.empty()
                  ? compile_source_capture(compiler, model, passes,
                                           /*model_only=*/true, &stanc_err)
                  : read_mir(mir_path);
        if (mir.empty())
          throw std::runtime_error(
              mir_path.empty() ? "the Stan compiler exited without output"
                               : "the MIR file is empty");
      } catch (const std::exception& e) {
        const RunOutput fail = stanc_failure_output(stanc_err, e);
        if (jit_bits) {
          emit({{"id", id_val},
                {"jit_bits", true},
                {"jit", fail.to_json()},
                {"interp", fail.to_json()}});
        } else {
          Json resp = fail.to_json();
          resp["id"] = id_val;
          emit(resp);
        }
        continue;
      }

#ifndef _WIN32
      stanli::CompileOptions compile_options;
      if (jit_bits) {
        const JitBitsOutput res = run_jit_bits_posix(
            mir, data_path, stanc_err, points, variant, wa_values,
            compile_options, env_sets, env_unsets, fds, proto_fd);
        emit({{"id", id_val},
              {"jit_bits", true},
              {"jit", res.jit.to_json()},
              {"interp", res.interp.to_json()}});
      } else {
        const RunOutput res = run_single_forked_posix(
            mir, data_path, stanc_err, points, variant, wa_values,
            compile_options, env_sets, env_unsets, fds, proto_fd);
        Json resp = res.to_json();
        resp["id"] = id_val;
        emit(resp);
      }
#else
      std::filesystem::path mir_file = mir_path;
      bool remove_mir = false;
      if (mir_path.empty()) {
        mir_file = unique_temp_path_win("mir");
        std::ofstream mf(mir_file, std::ios::binary);
        if (!mf) throw std::runtime_error("cannot write temporary MIR file");
        mf.write(mir.data(), static_cast<std::streamsize>(mir.size()));
        remove_mir = true;
      }
      struct MirCleanup {
        std::filesystem::path p;
        bool active;
        ~MirCleanup() {
          if (active) {
            std::error_code ec;
            std::filesystem::remove(p, ec);
          }
        }
      } mir_cleanup{mir_file, remove_mir};
      if (jit_bits) {
        auto is_jit_key = [](const std::string& k) {
          return _stricmp(k.c_str(), "STANLI_DISABLE_JIT") == 0 ||
                 _stricmp(k.c_str(), "STANLI_JIT_FORCE") == 0 ||
                 _stricmp(k.c_str(), "STANLI_JIT_STATS") == 0;
        };
        auto strip_jit_keys = [&](auto* sets_p, auto* unsets_p) {
          sets_p->erase(std::remove_if(sets_p->begin(), sets_p->end(),
                                       [&](const auto& kv) {
                                         return is_jit_key(kv.first);
                                       }),
                        sets_p->end());
          unsets_p->erase(
              std::remove_if(unsets_p->begin(), unsets_p->end(), is_jit_key),
              unsets_p->end());
        };
        auto jit_sets = env_sets;
        auto jit_unsets = env_unsets;
        strip_jit_keys(&jit_sets, &jit_unsets);
        jit_sets.emplace_back("STANLI_JIT_FORCE", "1");
        jit_sets.emplace_back("STANLI_JIT_STATS", "1");
        jit_unsets.emplace_back("STANLI_DISABLE_JIT");
        auto interp_sets = env_sets;
        auto interp_unsets = env_unsets;
        strip_jit_keys(&interp_sets, &interp_unsets);
        interp_sets.emplace_back("STANLI_DISABLE_JIT", "1");
        interp_unsets.emplace_back("STANLI_JIT_FORCE");
        interp_unsets.emplace_back("STANLI_JIT_STATS");
        const RunOutput jit_res =
            run_self_mir_win(model, data_path, mir_file, stanc_err, points,
                             variant, wa_values, jit_sets, jit_unsets);
        const RunOutput interp_res =
            run_self_mir_win(model, data_path, mir_file, stanc_err, points,
                             variant, wa_values, interp_sets, interp_unsets);
        emit({{"id", id_val},
              {"jit_bits", true},
              {"jit", jit_res.to_json()},
              {"interp", interp_res.to_json()}});
      } else {
        const RunOutput res =
            run_self_mir_win(model, data_path, mir_file, stanc_err, points,
                             variant, wa_values, env_sets, env_unsets);
        Json resp = res.to_json();
        resp["id"] = id_val;
        emit(resp);
      }
#endif
    } catch (const std::exception& e) {
      emit({{"id", id_val}, {"error", e.what()}});
    }
  }
#ifndef _WIN32
  std::fclose(proto_out);
#endif
  return 0;
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--compiler") {
#if defined(__clang__)
    std::puts("clang");
#elif defined(__GNUC__)
    std::puts("gcc");
#elif defined(_MSC_VER)
    std::puts("msvc");
#else
    std::puts("unknown");
#endif
    return 0;
  }
  uint32_t ablate_mask = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--ablate-pass" && i + 1 < argc &&
        std::string(argv[i + 1]) == "list") {
      stanli::print_ablate_passes(stdout);
      return 0;
    }
    if (a == "--ablate-pass=list") {
      stanli::print_ablate_passes(stdout);
      return 0;
    }
  }
  if (argc >= 2 && std::string(argv[1]) == "--batch") {
    std::string compiler;
    std::string passes;
    for (int i = 2; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--stanli-compile" && i + 1 < argc)
        compiler = argv[++i];
      else if (a == "--passes" && i + 1 < argc)
        passes = argv[++i];
      else {
        std::fprintf(stderr, "stanli_check: unknown --batch option '%s'\n",
                     a.c_str());
        return 2;
      }
    }
    return run_batch_mode(compiler, passes);
  }
  if (argc >= 3 && std::string(argv[1]) == "--emit-mir") {
    std::string passes;
    for (int i = 3; i + 1 < argc; ++i)
      if (std::string(argv[i]) == "--passes") passes = argv[++i];
    try {
      const std::string mir = stanli::tooling::compile_source(
          "", argv[2], passes, /*model_only=*/false);
      std::fwrite(mir.data(), 1, mir.size(), stdout);
      return 0;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "%s\n", e.what());
      return 1;
    }
  }
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: stanli_check model.stan data.json "
                 "[--stanli-compile PATH | --mir PATH]\n"
                 "       [--point N | --points N,N,...] [--wa-values] "
                 "[--columns] [--passes SPEC] [--jit-bits]\n"
                 "       [--paths] [--cross [--cross-one lp|grad|wa] "
                 "[--draw-variant N] [--cross-points N] [--cross-rel-tol T]\n"
                 "        [--cross-corpus] [--ledger PATH]]\n"
                 "       [--dump-passes=STAGES] [--dump-dir=DIR] "
                 "[--ablate-pass NAME[,NAME...]|list] "
                 "[--status-json PATH]\n"
                 "       stanli_check --batch [--stanli-compile PATH] "
                 "[--passes SPEC]\n"
                 "       stanli_check --emit-mir model.stan [--passes SPEC]\n"
                 "       stanli_check --compiler\n");
    return 2;
  }
  std::string compiler;
  std::string mir_path;
  int variant = 0;
  std::vector<int> points;
  bool columns_only = false;
  bool wa_values = false;
  bool jit_bits = false;
  bool paths_only = false;
  bool cross = false;
  std::string passes;
  std::string cross_one;
  std::string ledger_path = "tests/cross_path_ledger.json";
  int draw_variant = -1;
  int cross_points = stanli::cross::kDefaultPoints;
  double cross_rel_tol = 0.0;
  bool cross_corpus = false;
  std::string dump_stages, dump_dir;
  std::string status_path;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a.rfind("--dump-passes=", 0) == 0)
      dump_stages = a.substr(sizeof("--dump-passes=") - 1);
    else if (a.rfind("--dump-dir=", 0) == 0)
      dump_dir = a.substr(sizeof("--dump-dir=") - 1);
    else if (a == "--columns")
      columns_only = true;
    else if (a == "--wa-values")
      wa_values = true;
    else if (a == "--jit-bits")
      jit_bits = true;
    else if (a == "--paths")
      paths_only = true;
    else if (a == "--cross")
      cross = true;
    else if (a == "--passes" && i + 1 < argc)
      passes = argv[++i];
    else if (a == "--cross-one" && i + 1 < argc)
      cross_one = argv[++i];
    else if (a == "--draw-variant" && i + 1 < argc)
      draw_variant = std::atoi(argv[++i]);
    else if (a == "--cross-points" && i + 1 < argc)
      cross_points = std::atoi(argv[++i]);
    else if (a == "--cross-rel-tol" && i + 1 < argc)
      cross_rel_tol = std::atof(argv[++i]);
    else if (a == "--cross-corpus")
      cross_corpus = true;
    else if (a == "--status-json" && i + 1 < argc)
      status_path = argv[++i];
    else if (a == "--ledger" && i + 1 < argc)
      ledger_path = argv[++i];
    else if (a == "--ablate-pass" || a.rfind("--ablate-pass=", 0) == 0) {
      std::string spec;
      if (a == "--ablate-pass") {
        if (i + 1 >= argc) {
          std::fprintf(stderr,
                       "stanli_check: --ablate-pass requires a value\n");
          return 2;
        }
        spec = argv[++i];
      } else {
        spec = a.substr(sizeof("--ablate-pass=") - 1);
      }
      std::string err;
      if (!stanli::parse_ablate_passes(spec, &ablate_mask, &err)) {
        std::fprintf(stderr, "stanli_check: %s\n", err.c_str());
        return 2;
      }
    } else if (a == "--stanc") {
      std::fprintf(stderr,
                   "stanli_check: --stanc was removed; stanli reads only "
                   "portable MIR from stanli-compile or the embedded "
                   "compiler\n");
      return 2;
    } else if (a == "--fast-math") {
      std::fprintf(stderr,
                   "stanli_check: --fast-math was removed; stanli runs in a "
                   "single accurate default mode\n");
      return 2;
    } else if (a == "--interp") {
      std::fprintf(stderr,
                   "stanli_check: --interp was removed; use CmdStan reference "
                   "verification or --cross instead\n");
      return 2;
    } else if (a == "--stanli-compile" && i + 1 < argc)
      compiler = argv[++i];
    else if (a == "--mir" && i + 1 < argc)
      mir_path = argv[++i];
    else if (a == "--point" && i + 1 < argc)
      variant = std::atoi(argv[++i]);
    else if (a == "--points" && i + 1 < argc) {
      if (!parse_points(argv[++i], &points)) {
        std::fprintf(stderr, "stanli_check: bad --points list\n");
        return 2;
      }
    } else {
      std::fprintf(stderr, "stanli_check: unknown option '%s'\n", a.c_str());
      return 2;
    }
  }
  if (!compiler.empty() && !mir_path.empty()) {
    std::fprintf(stderr,
                 "stanli_check: --stanli-compile and --mir are mutually "
                 "exclusive\n");
    return 2;
  }
  if (jit_bits &&
      (paths_only || cross || columns_only || !status_path.empty() ||
       !dump_stages.empty() || !dump_dir.empty())) {
    std::fprintf(stderr,
                 "stanli_check: --jit-bits cannot be combined with --paths, "
                 "--cross, --columns, --dump-passes, --dump-dir or "
                 "--status-json\n");
    return 2;
  }
  if ((!dump_stages.empty() || !dump_dir.empty() || !status_path.empty()) &&
      (paths_only || cross)) {
    std::fprintf(stderr,
                 "stanli_check: --dump-passes, --dump-dir and --status-json "
                 "apply to the ordinary evaluation, not --paths or --cross\n");
    return 2;
  }

  if (jit_bits) {
    std::string stanc_err;
    std::string mir;
    try {
      mir = mir_path.empty()
                ? compile_source_capture(compiler, argv[1], passes,
                                         /*model_only=*/true, &stanc_err)
                : read_mir(mir_path);
      if (mir.empty())
        throw std::runtime_error(mir_path.empty()
                                     ? "the Stan compiler exited without output"
                                     : "the MIR file is empty");
    } catch (const std::exception& e) {
      const RunOutput fail = stanc_failure_output(stanc_err, e);
      const Json resp = {{"jit", fail.to_json()}, {"interp", fail.to_json()}};
      std::puts(resp.dump().c_str());
      return 0;
    }
#ifndef _WIN32
    install_child_forwarders(SIGTERM);
    stanli::CompileOptions compile_options;
    BatchFdsPosix fds;
    const JitBitsOutput res =
        run_jit_bits_posix(mir, argv[2], stanc_err, points, variant, wa_values,
                           compile_options, {}, {}, fds, -1);
    std::puts(res.to_json().dump().c_str());
    return 0;
#else
    std::filesystem::path mir_file = mir_path;
    bool remove_mir = false;
    if (mir_path.empty()) {
      mir_file = unique_temp_path_win("mir");
      std::ofstream mf(mir_file, std::ios::binary);
      if (!mf) {
        std::fprintf(stderr, "stanli_check: cannot write temporary MIR file\n");
        return 1;
      }
      mf.write(mir.data(), static_cast<std::streamsize>(mir.size()));
      remove_mir = true;
    }
    struct MirCleanup {
      std::filesystem::path p;
      bool active;
      ~MirCleanup() {
        if (active) {
          std::error_code ec;
          std::filesystem::remove(p, ec);
        }
      }
    } mir_cleanup{mir_file, remove_mir};
    const RunOutput jit_res = run_self_mir_win(
        argv[1], argv[2], mir_file, stanc_err, points, variant, wa_values,
        {{"STANLI_JIT_FORCE", "1"}, {"STANLI_JIT_STATS", "1"}},
        {"STANLI_DISABLE_JIT"});
    const RunOutput interp_res =
        run_self_mir_win(argv[1], argv[2], mir_file, stanc_err, points, variant,
                         wa_values, {{"STANLI_DISABLE_JIT", "1"}},
                         {"STANLI_JIT_FORCE", "STANLI_JIT_STATS"});
    const Json resp = {{"jit", jit_res.to_json()},
                       {"interp", interp_res.to_json()}};
    std::puts(resp.dump().c_str());
    return 0;
#endif
  }

  StatusFile status;
  if (!status_path.empty()) {
    try {
      status.open(status_path);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "stanli_check: %s\n", e.what());
      return 2;
    }
  }

  std::string mir;
  try {
    mir = mir_path.empty()
              ? stanli::tooling::compile_source(compiler, argv[1], passes)
              : read_mir(mir_path);
    if (mir.empty())
      throw std::runtime_error(mir_path.empty()
                                   ? "the Stan compiler exited without output"
                                   : "the MIR file is empty");
  } catch (const std::exception& e) {
    status.write(failure("stanc", e));
    const std::string what = e.what();
    std::fprintf(stderr, "%s\n", what.c_str());
    if (!status.is_open()) {
      std::printf("COMPILE_FAIL %s\n",
                  points.empty() ? what.substr(0, what.find('\n')).c_str()
                                 : one_line(what).c_str());
    }
    return 1;
  }

  // --paths / --cross: stanli against itself. Both need the data and the
  // MIR but not the ordinary single compile, so they answer here and exit.
  if (paths_only || cross) {
    stanli::DataMap data;
    try {
      data = stanli::DataMap::from_json_file(argv[2]);
    } catch (const std::exception& e) {
      status.write(failure("data", e));
      std::printf("COMPILE_FAIL data: %s\n", e.what());
      return 1;
    }
    // The model name the report prints and the ledger keys on: the .stan
    // basename, so an entry survives the file being moved.
    std::string name = argv[1];
    const size_t slash = name.find_last_of("/\\");
    if (slash != std::string::npos) name = name.substr(slash + 1);
    const size_t dot = name.rfind(".stan");
    if (dot != std::string::npos) name = name.substr(0, dot);

    if (paths_only) {
      std::string err;
      const stanli::cross::Paths p =
          stanli::cross::path_report(mir, data, &err);
      if (!err.empty()) {
        std::printf("COMPILE_FAIL %s\n", err.c_str());
        return 1;
      }
      std::printf("PATHS %s ops %lld, %s\n", name.c_str(), (long long)p.ops,
                  p.line().c_str());
      if (!cross) return 0;
    }

    const stanli::cross::Ledger led = stanli::cross::Ledger::load(ledger_path);
    if (!led.error.empty()) {
      std::printf("CROSS LEDGER_BAD %s\n", led.error.c_str());
      return 1;
    }
    stanli::cross::Options opt;
    opt.model = name;
    opt.repro_model = argv[1];
    opt.repro_data = argv[2];
    opt.only = cross_one;
    opt.variant = draw_variant;
    opt.points = cross_points < 1 ? 1 : cross_points;
    opt.rel_tol = cross_rel_tol;
    opt.corpus = cross_corpus;
    const stanli::cross::Result r =
        stanli::cross::run_matrix(mir, data, opt, led);
    std::fputs(r.report.c_str(), stdout);
    if (!r.skipped.empty()) {
      std::printf("CROSS SKIP %s %s\n", name.c_str(), r.skipped.c_str());
      return 0;
    }
    std::printf(
        "CROSS %s %s variant %d: %d comparisons, %d failures, %d declared; "
        "write_array %s\n",
        r.ok ? "OK" : "FAIL", name.c_str(), r.variant, r.comparisons,
        r.failures, r.declared, r.wa_ran ? "evaluated" : "not evaluated");
    if (opt.rel_tol > 0.0)
      std::printf("  %d mismatches within --cross-rel-tol %g\n", r.within_tol,
                  opt.rel_tol);
    std::printf("  paths: %s\n", r.paths.line().c_str());
    std::string changed;
    for (const auto& [config, did] : r.changed)
      if (did) changed += " " + config;
    std::printf("  changed by:%s\n",
                changed.empty() ? " none" : changed.c_str());
    return r.ok ? 0 : 1;
  }

  stanli::CompiledModel cm;
  const char* stage = "data";
  try {
    stanli::DataMap data = stanli::DataMap::from_json_file(argv[2]);
    stage = "model";
    stanli::CompileOptions compile_options;
    compile_options.ablate_passes =
        ablate_mask | stanli::ablate_passes_from_env();
    stanli::apply_runtime_ablate_env(compile_options.ablate_passes);
    // Keep outline_parfor enabled (the CompileOptions default) so
    // check_jit_bits and verify_refs continue to test outlined OP_PAR_FOR
    // child programs alongside inline loops.
    if (!dump_stages.empty() || !dump_dir.empty()) {
      compile_options.dump_passes = dump_dir.empty() ? "-" : dump_dir;
      compile_options.dump_stages = dump_stages;
    }
    cm = stanli::compile_model(mir, data, 1, compile_options);
  } catch (const std::exception& e) {
    status.write(failure(stage, e));
    std::string what = e.what();
    const size_t nl = what.find('\n');
    if (nl != std::string::npos && points.empty()) what = what.substr(0, nl);
    if (!points.empty()) what = one_line(what);
    if (status.is_open())
      std::fprintf(stderr, "%s\n", e.what());
    else
      std::printf("COMPILE_FAIL %s\n", what.c_str());
    return 1;
  }

  return eval_compiled_model(cm, points, variant, wa_values, columns_only,
                             status);
}
