// stanli_cli_run: the stanli command line inside the shared library, so
// that a host such as the Python package's `stanli` command runs the same
// program as the standalone executable without shipping a second copy of
// the runtime.
#include <stanli/cli.h>

#include "entry.hpp"

extern "C" int stanli_cli_run(int argc, const char* const* argv) {
  if (argc < 0 || (argc > 0 && argv == nullptr)) return 2;
  return stanli::cli::main_entry(argc, argv, "stanli");
}
