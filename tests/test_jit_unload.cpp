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
#endif

#include <chrono>
#include <cstdio>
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
void lib_close(Lib lib) { FreeLibrary(lib); }
// The name the loader knows the library by: the file name of the path.
bool lib_loaded(const char* path) {
  const std::string p(path);
  const size_t slash = p.find_last_of("/\\");
  const std::string name = slash == std::string::npos ? p : p.substr(slash + 1);
  return GetModuleHandleA(name.c_str()) != nullptr;
}
std::string lib_error() { return "error " + std::to_string(GetLastError()); }
#else
using Lib = void*;
Lib lib_open(const char* path) { return dlopen(path, RTLD_NOW | RTLD_LOCAL); }
void* lib_symbol(Lib lib, const char* name) { return dlsym(lib, name); }
void lib_close(Lib lib) { dlclose(lib); }
bool lib_loaded(const char* path) {
  void* still = dlopen(path, RTLD_NOW | RTLD_NOLOAD);
  if (still) dlclose(still);
  return still != nullptr;
}
std::string lib_error() { return dlerror(); }
#endif

struct Api {
  void* (*model_new)(const char*, const char*, const void*, char*, size_t);
  int (*grad)(void*, const double*, double*, double*);
  void (*model_free)(void*);
};

// A program long enough to compile at its first run, and slow enough to
// compile (about 40 ms on an M3) that the unload comes while it runs.
std::string model_code() {
  std::string code = "parameters { real x; } model {\n";
  for (int k = 1; k <= 600; ++k)
    code += "  target += -0.5 * square(x - " + std::to_string(k) + ") / " +
            std::to_string(k + 1) + ";\n";
  return code + "}\n";
}

bool one_round(const char* path, bool free_model, int settle_ms) {
  Lib lib = lib_open(path);
  if (!lib) {
    std::printf("FAIL open: %s\n", lib_error().c_str());
    return false;
  }
  Api api;
  api.model_new = reinterpret_cast<decltype(api.model_new)>(
      lib_symbol(lib, "stanli_model_new_from_stan_with_opts"));
  api.grad =
      reinterpret_cast<decltype(api.grad)>(lib_symbol(lib, "stanli_grad"));
  api.model_free = reinterpret_cast<decltype(api.model_free)>(
      lib_symbol(lib, "stanli_model_free"));
  if (!api.model_new || !api.grad || !api.model_free) {
    std::printf("FAIL symbol lookup\n");
    return false;
  }
  char err[4096] = {0};
  const std::string code = model_code();
  void* m = api.model_new(code.c_str(), "{}", nullptr, err, sizeof err);
  if (!m) {
    std::printf("FAIL model: %s\n", err);
    return false;
  }
  const double q = 0.5;
  double lp = 0, g = 0;
  if (api.grad(m, &q, &lp, &g) != 0) {
    std::printf("FAIL gradient\n");
    return false;
  }
  if (free_model) api.model_free(m);
  lib_close(lib);
  const bool still = lib_loaded(path);
  if (settle_ms >= 1000)
    std::printf("%s model: the library is %s after the unload call\n",
                free_model ? "freed" : "leaked",
                still ? "still loaded" : "unloaded");
  // Time for a worker that outlived the unload to touch unmapped code.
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

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::printf("usage: test_jit_unload LIBRARY\n");
    return 2;
  }
  for (const bool free_model : {true, false}) {
    if (!one_round(argv[1], free_model, 1500)) return 1;
#ifdef _WIN32
    if (!unloads_soon(argv[1])) return 1;
#endif
  }
#ifdef _WIN32
  // The next round may load the library again while the last round's
  // thread still holds it; the settle time moves the unload call through
  // the compile.
  for (int k = 0; k < 50; ++k)
    if (!one_round(argv[1], k % 2 == 0, k % 5 * 4)) return 1;
  if (!unloads_soon(argv[1])) return 1;
#endif
  std::printf("test_jit_unload OK\n");
  return 0;
}
