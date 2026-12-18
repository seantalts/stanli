// stanli (and stanli_run, the same program under its older name): Stan
// models from the command line, with CmdStan's arguments and CSV files.
//
//   stanli model.stan data.json [--seed N] [--warmup N] [--samples N] ...
//   stanli model.stan sample num_samples=1000 data file=data.json \
//       output file=out.csv
//   stanli summary out_1.csv out_2.csv
//   stanli diagnose out_1.csv out_2.csv
//
// `stanli --help` lists every argument; tools/cli/options.cpp holds the one
// table they come from.
//
// Without an output file the draws go to stdout as plain CSV (no `#`
// lines), chain after chain, which is what scripts that read stanli_run's
// stdout expect: constrained parameters, transformed parameters and
// generated quantities, with --sampler-stats prepending CmdStan's seven
// sampler columns (lp__, accept_stat__, stepsize__, treedepth__,
// n_leapfrog__, divergent__, energy__), which is what tools/sampler_trace.py
// diffs against a real CmdStan run. With `output file=out.csv` (or
// --output) each chain writes a CmdStan CSV file instead: the configuration
// block, the sampler columns, the adaptation block and the timing block,
// so CmdStan's readers (cmdstanr, posterior, stansummary) read it as their
// own.
//
// --threads-per-chain 0, the default, is auto: as capi.h's
// STANLI_THREADS_PER_CHAIN_AUTO, chains get spare cores only for long
// outlined loops, and only when STAN_NUM_THREADS is unset and the chains
// leave cores free. --threads-per-chain 1 keeps every chain on one thread.
//
// --timings prints the prep, sampling and output seconds to stderr;
// --timings-json writes them to PATH as {"prep_s", "sample_s", "output_s"}.
//
// --summary prints stansummary's table and the convergence checks
// (divergences, treedepth saturation, E-BFMI, rank-normalized split-Rhat,
// bulk/tail ESS) to stderr, leaving stdout a clean CSV.
//
// Built with the stanc3 embed object this needs nothing else on the
// machine: no C++ toolchain, no separate compiler binary. Without it,
// stanli-compile is found beside the executable or on PATH. --stanli-compile
// selects it explicitly.
#include "../runtime/src/version.hpp"
#include "cli/options.hpp"
#include "cli/run.hpp"
#include "stanc_process.hpp"

#include <cstdio>
#include <exception>

#ifndef STANLI_CLI_NAME
#define STANLI_CLI_NAME "stanli"
#endif

int main(int argc, char** argv) {
  namespace cli = stanli::cli;
  const std::string program = STANLI_CLI_NAME;
  try {
    const cli::Invocation inv = cli::parse_command_line(argc, argv, program);
    switch (inv.command) {
      case cli::Command::Help:
        std::fputs(cli::usage(program).c_str(), stdout);
        return 0;
      case cli::Command::Version:
        std::printf("stanli %s\n", STANLI_VERSION);
        return 0;
      case cli::Command::Summary:
        return cli::run_summary(inv);
      case cli::Command::Diagnose:
        return cli::run_diagnose(inv);
      case cli::Command::Run:
        return cli::run_model(inv);
    }
  } catch (const cli::UsageError& e) {
    std::fprintf(stderr, "%s: %s\nRun '%s --help' for usage.\n",
                 program.c_str(), e.what(), program.c_str());
    return 2;
  } catch (const stanli::tooling::CompileError& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s: %s\n", program.c_str(), e.what());
    return 1;
  }
  return 0;
}
