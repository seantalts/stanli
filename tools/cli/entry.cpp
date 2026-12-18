#include "entry.hpp"

#include "../../runtime/src/version.hpp"
#include "../stanc_process.hpp"
#include "options.hpp"
#include "run.hpp"

#include <cstdio>
#include <exception>

namespace stanli::cli {

namespace {

int dispatch(int argc, const char* const* argv, const std::string& program) {
  try {
    const Invocation inv = parse_command_line(argc, argv, program);
    switch (inv.command) {
      case Command::Help:
        std::fputs(usage(program).c_str(), stdout);
        return 0;
      case Command::Version:
        std::printf("stanli %s\n", STANLI_VERSION);
        return 0;
      case Command::Summary:
        return run_summary(inv);
      case Command::Diagnose:
        return run_diagnose(inv);
      case Command::Run:
        return run_model(inv);
    }
  } catch (const UsageError& e) {
    std::fprintf(stderr, "%s: %s\nRun '%s --help' for usage.\n",
                 program.c_str(), e.what(), program.c_str());
    return 2;
  } catch (const stanli::tooling::CompileError& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s: %s\n", program.c_str(), e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "%s: unknown error\n", program.c_str());
    return 1;
  }
  return 0;
}

}  // namespace

int main_entry(int argc, const char* const* argv, const std::string& program) {
  const int rc = dispatch(argc, argv, program);
  // A host process such as Python keeps running after this returns, so the
  // output must be out of the C buffers before it writes anything itself.
  std::fflush(stdout);
  std::fflush(stderr);
  return rc;
}

}  // namespace stanli::cli
