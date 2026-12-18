// The commands: a model run by method, and the CSV tools.
#pragma once

#include "options.hpp"

#include <stanli/capi.h>

#include <cstdint>
#include <string>
#include <vector>

namespace stanli::cli {

// Exit codes: 0 success, 1 a failed run or unreadable input, 2 a usage
// error (thrown as UsageError).
int run_model(const Invocation& inv);
int run_summary(const Invocation& inv);
int run_diagnose(const Invocation& inv);

// The model's portable MIR, from the embedded compiler or stanli-compile.
// Throws tooling::CompileError with the compiler's message.
std::string compile_model_source(const Invocation& inv);

// NUTS, streaming each chain's draws to stdout or to its CSV file.
int run_nuts(const Invocation& inv);

// Everything else, through the C API: fixed_param, optimize, variational,
// pathfinder, laplace and generate_quantities.
int run_other_method(const Invocation& inv);

// The checked random seed, chain id and thread counts every method reads.
uint32_t seed_of(const Arguments& args);
int chain_id_of(const Arguments& args);

// init=: a radius (true, and `radius` set) or a JSON file of constrained
// values (false, and `file` set).
bool init_radius_of(const Arguments& args, double& radius, std::string& file);

// A value outside its range: a UsageError naming the argument.
void require(bool ok, const std::string& message);

}  // namespace stanli::cli
