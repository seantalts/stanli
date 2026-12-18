// The whole command line as one call, shared by the stanli executable and
// stanli_cli_run in the shared library.
#pragma once

#include <string>

namespace stanli::cli {

// Runs one command line and returns the exit code: 0 success, 1 a failed
// run or unreadable input, 2 a usage error. `program` names the command in
// messages ("stanli" or "stanli_run"). Never throws.
int main_entry(int argc, const char* const* argv, const std::string& program);

}  // namespace stanli::cli
