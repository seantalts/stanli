// Fallback implementation of stanli::embedded_stanc_compile() for test
// binaries built without STANLI_EMBED_STANC (e.g. ASan/TSan CI jobs that reuse
// the cached portable `stanli-compile` binary instead of linking OCaml).
#include "../tools/stanc_process.hpp"

#include <stanli/stanc_result.hpp>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace stanli {

StancResult embedded_stanc_compile(const char* stan_code, const char* filename,
                                   const char* const* /*include_paths*/,
                                   size_t /*include_path_count*/, int flags,
                                   const char* passes) {
  static std::atomic<uint64_t> counter{0};
  std::string compiler;
  if (const char* env = std::getenv("STANLI_PORTABLE_COMPILER"); env && *env) {
    compiler = env;
  } else {
    compiler = tooling::find_portable_compiler(tooling::executable_directory());
#ifdef STANLI_PORTABLE_COMPILER_PATH
    if (compiler.empty()) compiler = STANLI_PORTABLE_COMPILER_PATH;
#endif
  }
  if (compiler.empty()) {
    StancResult r;
    r.error = "no portable stanli-compile found (set STANLI_PORTABLE_COMPILER)";
    return r;
  }

  const auto stamp =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const auto id = counter.fetch_add(1, std::memory_order_relaxed);
  const std::string stem = filename && *filename ? filename : "model.stan";
  const std::filesystem::path tmp_path =
      std::filesystem::temp_directory_path() /
      ("stanli_test_stanc_" + std::to_string(stamp) + "_" + std::to_string(id) +
       "_" + std::filesystem::path(stem).filename().string());
  {
    std::ofstream out(tmp_path, std::ios::binary);
    out << (stan_code ? stan_code : "");
  }
  StancResult res;
  try {
    res = tooling::run_portable_compiler(compiler, tmp_path.string(),
                                         passes ? passes : "",
                                         (flags & kStancModelOnly) != 0);
  } catch (const std::exception& e) {
    res.error = e.what();
  }
  std::error_code ec;
  std::filesystem::remove(tmp_path, ec);
  return res;
}

}  // namespace stanli
