// Unloading the runtime library while its JIT worker compiles. R unloads a
// package's library with dlclose; the library's exit handler must join the
// worker before the code goes away, or the thread runs unmapped code.
//
// Loads the shared library given as argv[1] with dlopen, builds a model
// whose program compiles at its first gradient, takes that gradient (which
// queues the compile on the worker), then unloads the library at once,
// first with the model freed and then with it leaked. A crash or a hang
// fails; ctest's timeout catches the hang.
#include <dlfcn.h>

#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace {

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

bool one_round(const char* path, bool free_model) {
  void* lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!lib) {
    std::printf("FAIL dlopen: %s\n", dlerror());
    return false;
  }
  Api api;
  api.model_new = reinterpret_cast<decltype(api.model_new)>(
      dlsym(lib, "stanli_model_new_from_stan_with_opts"));
  api.grad = reinterpret_cast<decltype(api.grad)>(dlsym(lib, "stanli_grad"));
  api.model_free = reinterpret_cast<decltype(api.model_free)>(
      dlsym(lib, "stanli_model_free"));
  if (!api.model_new || !api.grad || !api.model_free) {
    std::printf("FAIL dlsym\n");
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
  dlclose(lib);
  void* still = dlopen(path, RTLD_NOW | RTLD_NOLOAD);
  std::printf("%s model: the library is %s after dlclose\n",
              free_model ? "freed" : "leaked",
              still ? "still loaded" : "unloaded");
  if (still) dlclose(still);
  // Time for a worker that outlived the unload to touch unmapped code.
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::printf("usage: test_jit_unload LIBRARY\n");
    return 2;
  }
  for (const bool free_model : {true, false})
    if (!one_round(argv[1], free_model)) return 1;
  std::printf("test_jit_unload OK\n");
  return 0;
}
