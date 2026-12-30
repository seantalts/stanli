// Unloading the runtime library while its JIT worker compiles. R unloads a
// package's library with dlclose; the library's exit handler must join the
// worker before the code goes away, or the thread runs unmapped code.
//
// Loads the shared library given as argv[1] with dlopen, builds a model
// whose program compiles at its first gradient, takes that gradient (which
// queues the compile on the worker), then unloads the library at once,
// first with the model freed and then with it leaked. A crash or a hang
// fails; ctest's timeout catches the hang.
//
// Windows cannot join a thread while a library unloads, so there the worker
// thread holds a reference to the library and gives it back when its queue
// is empty (stanlir_runner.cpp). FreeLibrary then returns with the library
// still loaded while a compile runs, and the library must go away soon
// after. The Windows run checks that, and repeats the rounds quickly to
// cover an unload at different moments of a compile.
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#endif

#include <stanli/capi.h>
#ifndef STANLI_EMBED_STANC
#include "../tools/stanc_process.hpp"
#include <filesystem>
#include <fstream>
#endif

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

#ifdef _WIN32
using Lib = HMODULE;
Lib lib_open(const char* path) { return LoadLibraryA(path); }
void* lib_symbol(Lib lib, const char* name) {
  return reinterpret_cast<void*>(GetProcAddress(lib, name));
}
bool lib_close(Lib lib) { return FreeLibrary(lib) != 0; }
// The name the loader knows the library by: the file name of the path.
bool lib_loaded(const char* path) {
  const std::string p(path);
  const size_t slash = p.find_last_of("/\\");
  const std::string name = slash == std::string::npos ? p : p.substr(slash + 1);
  return GetModuleHandleA(name.c_str()) != nullptr;
}
std::string lib_error() { return "error " + std::to_string(GetLastError()); }
void set_env_var(const char* name, const char* val) {
  _putenv_s(name, val ? val : "");
}
#else
using Lib = void*;
Lib lib_open(const char* path) { return dlopen(path, RTLD_NOW | RTLD_LOCAL); }
void* lib_symbol(Lib lib, const char* name) { return dlsym(lib, name); }
bool lib_close(Lib lib) { return dlclose(lib) == 0; }
bool lib_loaded(const char* path) {
  void* still = dlopen(path, RTLD_NOW | RTLD_NOLOAD);
  if (still) dlclose(still);
  return still != nullptr;
}
std::string lib_error() {
  const char* e = dlerror();
  return e ? e : "unknown dlerror";
}
void set_env_var(const char* name, const char* val) {
  if (val)
    setenv(name, val, 1);
  else
    unsetenv(name);
}
#endif

struct Api {
#ifdef STANLI_EMBED_STANC
  decltype(&stanli_model_new_from_stan) model_new = nullptr;
#else
  decltype(&stanli_model_new_with_opts) model_new_mir = nullptr;
#endif
  decltype(&stanli_grad) grad = nullptr;
  decltype(&stanli_model_free) model_free = nullptr;
};

#ifndef STANLI_EMBED_STANC
std::string compile_mir_portable(const std::string& code) {
  static std::string cached_mir;
  if (!cached_mir.empty()) return cached_mir;
  std::string compiler;
  if (const char* env = std::getenv("STANLI_PORTABLE_COMPILER"); env && *env)
    compiler = env;
  else {
    compiler = stanli::tooling::find_portable_compiler(
        stanli::tooling::executable_directory());
#ifdef STANLI_PORTABLE_COMPILER_PATH
    if (compiler.empty()) compiler = STANLI_PORTABLE_COMPILER_PATH;
#endif
  }
  if (compiler.empty()) {
    std::printf("FAIL no portable stanli-compile found\n");
    return {};
  }
  const auto tmp_path =
      std::filesystem::temp_directory_path() /
      ("stanli_jit_unload_" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()) +
       ".stan");
  {
    std::ofstream out(tmp_path, std::ios::binary);
    out << code;
  }
  try {
    const auto r =
        stanli::tooling::run_portable_compiler(compiler, tmp_path.string());
    if (r.mir) cached_mir = *r.mir;
  } catch (const std::exception& e) {
    std::printf("FAIL portable compile: %s\n", e.what());
  }
  std::error_code ec;
  std::filesystem::remove(tmp_path, ec);
  return cached_mir;
}
#endif

// A program long enough to compile at its first run, and slow enough to
// compile (about 40 ms on an M3) that the unload comes while it runs.
std::string model_code() {
  std::string code = "parameters { real x; } model {\n";
  for (int k = 1; k <= 600; ++k)
    code += "  target += -0.5 * square(x - " + std::to_string(k) + ") / " +
            std::to_string(k + 1) + ";\n";
  return code + "}\n";
}

bool check_grad(double x, double lp, double g) {
  double want_lp = 0.0, want_g = 0.0;
  for (int k = 1; k <= 600; ++k) {
    const double d = x - (double)k;
    const double inv = 1.0 / (double)(k + 1);
    want_lp += -0.5 * d * d * inv;
    want_g += -d * inv;
  }
  if (!std::isfinite(lp) || !std::isfinite(g) ||
      std::abs(lp - want_lp) > 1e-7 || std::abs(g - want_g) > 1e-8) {
    std::printf(
        "FAIL grad mismatch: lp=%.17g (want %.17g) g=%.17g (want %.17g)\n", lp,
        want_lp, g, want_g);
    return false;
  }
  return true;
}

bool one_round(const char* path, bool free_model, int pre_unload_ms,
               int extra_grads, int settle_ms) {
  Lib lib = lib_open(path);
  if (!lib) {
    std::printf("FAIL open: %s\n", lib_error().c_str());
    return false;
  }
  Api api;
#ifdef STANLI_EMBED_STANC
  api.model_new = reinterpret_cast<decltype(api.model_new)>(
      lib_symbol(lib, "stanli_model_new_from_stan"));
#else
  api.model_new_mir = reinterpret_cast<decltype(api.model_new_mir)>(
      lib_symbol(lib, "stanli_model_new_with_opts"));
#endif
  api.grad =
      reinterpret_cast<decltype(api.grad)>(lib_symbol(lib, "stanli_grad"));
  api.model_free = reinterpret_cast<decltype(api.model_free)>(
      lib_symbol(lib, "stanli_model_free"));
#ifdef STANLI_EMBED_STANC
  if (!api.model_new || !api.grad || !api.model_free) {
#else
  if (!api.model_new_mir || !api.grad || !api.model_free) {
#endif
    std::printf("FAIL symbol lookup\n");
    return false;
  }
  char err[4096] = {0};
  const std::string code = model_code();
#ifdef STANLI_EMBED_STANC
  stanli_model* m =
      api.model_new(code.c_str(), nullptr, "{}", nullptr, err, sizeof err);
#else
  const std::string mir = compile_mir_portable(code);
  if (mir.empty()) return false;
  stanli_model* m =
      api.model_new_mir(mir.c_str(), "{}", nullptr, err, sizeof err);
#endif
  if (!m) {
    std::printf("FAIL model: %s\n", err);
    return false;
  }
  const double q = 0.5;
  double lp = 0, g = 0;
  if (api.grad(m, &q, 1, &lp, &g, err, sizeof err) != 0) {
    std::printf("FAIL gradient\n");
    return false;
  }
  if (!check_grad(q, lp, g)) return false;
  if (pre_unload_ms > 0)
    std::this_thread::sleep_for(std::chrono::milliseconds(pre_unload_ms));
  for (int i = 0; i < extra_grads; ++i) {
    const double qi = q + 0.01 * (double)(i + 1);
    if (api.grad(m, &qi, 1, &lp, &g, err, sizeof err) != 0) {
      std::printf("FAIL post-compile gradient\n");
      return false;
    }
    if (!check_grad(qi, lp, g)) return false;
  }
  if (free_model) api.model_free(m);
  if (!lib_close(lib)) {
    std::printf("FAIL close: %s\n", lib_error().c_str());
    return false;
  }
  const bool still = lib_loaded(path);
  if (settle_ms >= 1000)
    std::printf("%s model: the library is %s after the unload call\n",
                free_model ? "freed" : "leaked",
                still ? "still loaded" : "unloaded");
  // Time for a worker that outlived the unload to touch unmapped code.
  if (settle_ms > 0)
    std::this_thread::sleep_for(std::chrono::milliseconds(settle_ms));
  return true;
}

#ifdef _WIN32
// The worker thread gives its reference back when its queue is empty.
bool unloads_soon(const char* path) {
  for (int k = 0; k < 600; ++k) {
    if (!lib_loaded(path)) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  std::printf("FAIL the library is still loaded 30 s after FreeLibrary\n");
  return false;
}
#endif

long long parse_stat(const std::string& text, const char* key) {
  const size_t pos = text.find(key);
  if (pos == std::string::npos) return -1;
  return std::strtoll(text.c_str() + pos + std::char_traits<char>::length(key),
                      nullptr, 10);
}

std::string resolve_self_exe(const char* argv0) {
#ifdef _WIN32
  std::vector<char> buf(MAX_PATH);
  for (;;) {
    const DWORD n = GetModuleFileNameA(nullptr, buf.data(), (DWORD)buf.size());
    if (n == 0) return argv0;
    if (n < buf.size() - 1) return std::string(buf.data(), n);
    if (buf.size() >= 32768) return argv0;
    buf.resize(buf.size() * 2);
  }
#else
#if defined(__linux__)
  std::vector<char> buf(4096);
  for (;;) {
    const ssize_t n = readlink("/proc/self/exe", buf.data(), buf.size());
    if (n <= 0) break;
    if ((size_t)n < buf.size()) return std::string(buf.data(), (size_t)n);
    if (buf.size() >= 65536) break;
    buf.resize(buf.size() * 2);
  }
#elif defined(__APPLE__)
  uint32_t sz = 0;
  _NSGetExecutablePath(nullptr, &sz);
  if (sz > 0) {
    std::vector<char> buf(sz);
    if (_NSGetExecutablePath(buf.data(), &sz) == 0)
      return std::string(buf.data());
  }
#endif
  // Fallback: resolve bare argv[0] against PATH in the parent so the child
  // only calls async-signal-safe execv() after fork().
  const std::string name(argv0);
  if (name.find('/') != std::string::npos) return name;
  if (const char* path_env = std::getenv("PATH")) {
    const std::string paths(path_env);
    size_t start = 0;
    while (start <= paths.size()) {
      const size_t colon = paths.find(':', start);
      const std::string dir =
          paths.substr(start, colon == std::string::npos ? std::string::npos
                                                         : colon - start);
      const std::string cand = (dir.empty() ? "." : dir) + "/" + name;
      struct stat st{};
      if (stat(cand.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
          access(cand.c_str(), X_OK) == 0)
        return cand;
      if (colon == std::string::npos) break;
      start = colon + 1;
    }
  }
  return "";
#endif
}

// Runs `<self> --sync-child lib_path` and captures its stderr through process
// exit so atexit always emits `stanli_jit summary:` even when dlclose leaves
// the DSO resident on glibc/macOS.
bool run_sync_child(const char* exe, const char* lib_path,
                    std::string& stderr_out) {
  stderr_out.clear();
  const std::string self = resolve_self_exe(exe);
  if (self.empty()) {
    std::printf("FAIL could not resolve self executable: %s\n", exe);
    return false;
  }
#ifdef _WIN32
  SECURITY_ATTRIBUTES sa{};
  sa.nLength = sizeof sa;
  sa.bInheritHandle = TRUE;
  HANDLE rd = nullptr, wr = nullptr;
  if (!CreatePipe(&rd, &wr, &sa, 0)) {
    std::printf("FAIL CreatePipe: %s\n", lib_error().c_str());
    return false;
  }
  if (!SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0)) {
    CloseHandle(rd);
    CloseHandle(wr);
    std::printf("FAIL SetHandleInformation: %s\n", lib_error().c_str());
    return false;
  }
  STARTUPINFOA si{};
  si.cb = sizeof si;
  si.dwFlags = STARTF_USESTDHANDLES;
  const HANDLE h_in = GetStdHandle(STD_INPUT_HANDLE);
  const HANDLE h_out = GetStdHandle(STD_OUTPUT_HANDLE);
  si.hStdInput = h_in == INVALID_HANDLE_VALUE ? nullptr : h_in;
  si.hStdOutput = h_out == INVALID_HANDLE_VALUE ? nullptr : h_out;
  si.hStdError = wr;
  PROCESS_INFORMATION pi{};
  std::string cmd =
      std::string("\"") + self + "\" --sync-child \"" + lib_path + "\"";
  std::vector<char> cmd_buf(cmd.begin(), cmd.end());
  cmd_buf.push_back('\0');
  const BOOL ok = CreateProcessA(self.c_str(), cmd_buf.data(), nullptr, nullptr,
                                 TRUE, 0, nullptr, nullptr, &si, &pi);
  CloseHandle(wr);
  if (!ok) {
    CloseHandle(rd);
    std::printf("FAIL CreateProcessA: %s\n", lib_error().c_str());
    return false;
  }
  char buf[512];
  DWORD n = 0;
  while (ReadFile(rd, buf, sizeof buf, &n, nullptr) && n > 0)
    stderr_out.append(buf, n);
  CloseHandle(rd);
  WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD code = 1;
  GetExitCodeProcess(pi.hProcess, &code);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
  if (code != 0) {
    std::printf("FAIL sync child exited with %lu\n%s\n", (unsigned long)code,
                stderr_out.c_str());
    return false;
  }
  return true;
#else
  int pfd[2];
  if (pipe(pfd) != 0) {
    std::printf("FAIL pipe\n");
    return false;
  }
  char* const child_argv[] = {const_cast<char*>(self.c_str()),
                              const_cast<char*>("--sync-child"),
                              const_cast<char*>(lib_path), nullptr};
  const pid_t pid = fork();
  if (pid < 0) {
    close(pfd[0]);
    close(pfd[1]);
    std::printf("FAIL fork\n");
    return false;
  }
  if (pid == 0) {
    close(pfd[0]);
    if (dup2(pfd[1], STDERR_FILENO) < 0) _exit(126);
    if (pfd[1] != STDERR_FILENO) close(pfd[1]);
    execv(self.c_str(), child_argv);
    _exit(127);
  }
  close(pfd[1]);
  char buf[512];
  for (;;) {
    const ssize_t n = read(pfd[0], buf, sizeof buf);
    if (n > 0) {
      stderr_out.append(buf, (size_t)n);
    } else if (n == 0) {
      break;
    } else if (errno != EINTR) {
      break;
    }
  }
  close(pfd[0]);
  int status = 0;
  pid_t w = -1;
  do {
    w = waitpid(pid, &status, 0);
  } while (w < 0 && errno == EINTR);
  if (w < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    std::printf("FAIL sync child status=%d\n%s\n", status, stderr_out.c_str());
    return false;
  }
  return true;
#endif
}

bool verify_jit_stats(const std::string& diag) {
  const long long code_bytes = parse_stat(diag, "code_bytes=");
  const size_t summary_pos = diag.find("stanli_jit summary:");
  if (diag.find("stanli_jit:") == std::string::npos ||
      diag.find("compiled ops=") == std::string::npos || code_bytes <= 0 ||
      summary_pos == std::string::npos) {
    std::printf(
        "FAIL expected native JIT compile and summary in STANLI_JIT_STATS:\n"
        "%s\n",
        diag.c_str());
    return false;
  }
  const std::string summary = diag.substr(summary_pos);
  const long long compiled = parse_stat(summary, "compiled=");
  const long long fallback = parse_stat(summary, "fallback=");
  const long long jit_runs = parse_stat(summary, "jit_runs=");
  if (compiled < 1 || fallback != 0 || jit_runs < 1) {
    std::printf(
        "FAIL expected compiled>=1, fallback==0, jit_runs>=1 in summary:\n"
        "%s\n",
        summary.c_str());
    return false;
  }
  return true;
}

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
// Exercises the pthread_atfork-protected install/slot locks across a real
// fork() without exec(): the child evaluates both an inherited compiled model
// and a freshly built model, then exits cleanly with _exit().
bool test_fork_without_exec(const char* path) {
  Lib lib = lib_open(path);
  if (!lib) {
    std::printf("FAIL fork open: %s\n", lib_error().c_str());
    return false;
  }
  Api api;
#ifdef STANLI_EMBED_STANC
  api.model_new = reinterpret_cast<decltype(api.model_new)>(
      lib_symbol(lib, "stanli_model_new_from_stan"));
#else
  api.model_new_mir = reinterpret_cast<decltype(api.model_new_mir)>(
      lib_symbol(lib, "stanli_model_new_with_opts"));
#endif
  api.grad =
      reinterpret_cast<decltype(api.grad)>(lib_symbol(lib, "stanli_grad"));
  api.model_free = reinterpret_cast<decltype(api.model_free)>(
      lib_symbol(lib, "stanli_model_free"));
#ifdef STANLI_EMBED_STANC
  if (!api.model_new || !api.grad || !api.model_free) return false;
#else
  if (!api.model_new_mir || !api.grad || !api.model_free) return false;
#endif
  const std::string code = model_code();
  const auto make_model = [&](char* err, size_t err_sz) -> stanli_model* {
#ifdef STANLI_EMBED_STANC
    return api.model_new(code.c_str(), nullptr, "{}", nullptr, err, err_sz);
#else
    const std::string mir = compile_mir_portable(code);
    if (mir.empty()) return nullptr;
    return api.model_new_mir(mir.c_str(), "{}", nullptr, err, err_sz);
#endif
  };
  set_env_var("STANLI_JIT_SYNC", "1");
  char err[4096] = {0};
  stanli_model* inherited = make_model(err, sizeof err);
  if (!inherited) {
    std::printf("FAIL fork parent model: %s\n", err);
    lib_close(lib);
    return false;
  }
  const double q = 0.5;
  double lp = 0.0, g = 0.0;
  if (api.grad(inherited, &q, 1, &lp, &g, err, sizeof err) != 0 ||
      !check_grad(q, lp, g)) {
    std::printf("FAIL fork parent grad: %s\n", err);
    api.model_free(inherited);
    lib_close(lib);
    return false;
  }
  const pid_t pid = fork();
  if (pid < 0) {
    std::printf("FAIL fork syscall\n");
    api.model_free(inherited);
    lib_close(lib);
    return false;
  }
  if (pid == 0) {
    double clp = 0.0, cg = 0.0;
    char cerr[4096] = {0};
    if (api.grad(inherited, &q, 1, &clp, &cg, cerr, sizeof cerr) != 0 ||
        !check_grad(q, clp, cg))
      _exit(10);
    stanli_model* fresh = make_model(cerr, sizeof cerr);
    if (!fresh) _exit(11);
    if (api.grad(fresh, &q, 1, &clp, &cg, cerr, sizeof cerr) != 0 ||
        !check_grad(q, clp, cg))
      _exit(12);
    api.model_free(fresh);
    api.model_free(inherited);
    _exit(0);
  }
  int status = 0;
  pid_t w = -1;
  do {
    w = waitpid(pid, &status, 0);
  } while (w < 0 && errno == EINTR);
  const bool child_ok =
      (w == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
  if (!child_ok)
    std::printf("FAIL fork child without exec status=%d\n", status);
  // Also confirm parent's inherited model still evaluates cleanly after fork.
  const bool parent_ok =
      api.grad(inherited, &q, 1, &lp, &g, err, sizeof err) == 0 &&
      check_grad(q, lp, g);
  api.model_free(inherited);
  lib_close(lib);
  set_env_var("STANLI_JIT_SYNC", nullptr);
  return child_ok && parent_ok;
}
#endif

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::strcmp(argv[1], "--sync-child") == 0) {
    set_env_var("STANLI_JIT_SYNC", "1");
    set_env_var("STANLI_JIT_STATS", "1");
    const bool ok = one_round(argv[2], true, 0, 8, 50);
#ifdef _WIN32
    if (!ok || !unloads_soon(argv[2])) return 1;
#else
    if (!ok) return 1;
#endif
    return 0;
  }
  if (argc != 2) {
    std::printf("usage: test_jit_unload LIBRARY\n");
    return 2;
  }
  // Unload immediately while background JIT compilation is in flight (freed
  // and leaked model).
  for (const bool free_model : {true, false}) {
    if (!one_round(argv[1], free_model, 0, 0, 1500)) return 1;
#ifdef _WIN32
    if (!unloads_soon(argv[1])) return 1;
#endif
  }
  // Unload after synchronous JIT compilation in a child process and assert
  // unconditionally that `stanli_jit summary:` reports compiled>=1,
  // fallback==0, and jit_runs>=1.
  std::string jit_diag;
  if (!run_sync_child(argv[0], argv[1], jit_diag) ||
      !verify_jit_stats(jit_diag))
    return 1;
#ifdef _WIN32
  // The next round may load the library again while the last round's
  // thread still holds it; the settle time moves the unload call through
  // the compile.
  for (int k = 0; k < 50; ++k)
    if (!one_round(argv[1], k % 2 == 0, 0, 0, k % 5 * 4)) return 1;
  if (!unloads_soon(argv[1])) return 1;
#else
  // Repeated load/compile/unload cycles on POSIX, sweeping the pre-unload
  // delay across active background compilation and freeing every model cleanly.
  for (int k = 0; k < 10; ++k)
    if (!one_round(argv[1], true, (k % 5) * 4, k % 3 == 0 ? 2 : 0, 0)) return 1;
  if (!test_fork_without_exec(argv[1])) return 1;
#endif
  std::printf("test_jit_unload OK\n");
  return 0;
}
