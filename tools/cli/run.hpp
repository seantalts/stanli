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
// Throws tooling::CompileError with the compiler's message. Prints a seed
// from the clock to stderr first when the CSV goes to stdout.
std::string compile_model_source(const Invocation& inv);

// NUTS, streaming each chain's draws to stdout or to its CSV file.
int run_nuts(const Invocation& inv);

// Everything else, through the C API: fixed_param, optimize, variational,
// pathfinder, laplace and generate_quantities.
int run_other_method(const Invocation& inv);

// The checked random seed and chain id that every method reads.
uint32_t seed_of(const Arguments& args);
int chain_id_of(const Arguments& args);

// The integer argument at `path`, checked to lie from `min` to INT_MAX
// before it is narrowed to int, so that a huge value cannot wrap around
// into one that passes the later checks.
int int_arg(const Arguments& args, const std::string& path, int64_t min);

// The chain id after checking that every chain's id, id + n_chains - 1,
// still fits in an int.
int first_chain_id(const Arguments& args, int n_chains);

// The CSV files that a run writes, one per chain, plus --timings-json.
// Throws a UsageError when one of them is also an input of the run (the
// model, data, init, metric_file, mode or fitted_params): opening it for
// writing would destroy the input before it is read. Also throws when a
// file's directory does not exist, so that a bad path fails before a long
// run. Nothing is opened or created here.
std::vector<std::string> planned_outputs(const Invocation& inv, int n_chains);

// init=: a radius (true, and `radius` set) or a JSON file of constrained
// values (false, and `file` set).
bool init_radius_of(const Arguments& args, double& radius, std::string& file);

// A value outside its range: a UsageError naming the argument.
void require(bool ok, const std::string& message);

}  // namespace stanli::cli
