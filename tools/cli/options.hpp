// The stanli command line: CmdStan's hierarchical `key=value` arguments,
// the shorter `--flag` spellings, and the stanli_run flags they grew from.
//
// One table (cmdstan_arguments) describes every CmdStan argument stanli
// accepts: its place in CmdStan's tree, its type and its default. Parsing,
// the `#` configuration block at the top of an output CSV, and the help text
// all read that table, so they cannot disagree about a name or a default.
#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace stanli::cli {

// A mistake on the command line: the message says what was wrong, and main
// prints it with a pointer to --help and exits 2.
struct UsageError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// One node of CmdStan's argument tree.
//   Group:  a name that opens a scope (`adapt`, `output`).
//   Choice: a value that selects one of its alternatives, each a Group whose
//           members apply only under that choice (`algorithm=hmc`).
//   Enum:   a value from a fixed list, with no members (`metric=diag_e`).
//   Int, Real, Bool, Text: plain values.
struct Arg {
  enum class Kind { Group, Choice, Enum, Int, Real, Bool, Text };
  std::string name;
  Kind kind = Kind::Group;
  std::string fallback;  // the default, as CmdStan prints it
  std::vector<Arg> children;
  std::vector<std::string> values;  // Enum only
  // A Choice alternative that CmdStan's config JSON leaves out entirely
  // (`fixed_param`), where other empty alternatives print as {}.
  bool unvalued = false;
};

// The root of the tree: `method`, `id`, `data`, `init`, `random`, `output`,
// `num_threads` and stanli's `threads_per_chain`.
const Arg& cmdstan_arguments();

// Argument values addressed by their path in the tree, with Choice nodes
// followed by the alternative's name: "method/sample/adapt/delta",
// "method/sample/algorithm/hmc/engine/nuts/max_depth", "output/file".
class Arguments {
 public:
  // Checks the value against the node's type and stores it.
  void set(const std::string& path, const std::string& value);
  bool given(const std::string& path) const;
  // The value, or the node's default when it was not given.
  const std::string& text(const std::string& path) const;
  int64_t integer(const std::string& path) const;
  double real(const std::string& path) const;
  bool flag(const std::string& path) const;
  const std::string& method() const { return text("method"); }

  // Every given argument that belongs to an alternative not chosen, as a
  // UsageError naming both: `num_samples` after `optimize`.
  void check_consistent() const;

  // CmdStan's configuration block: one `# ` line per argument on the active
  // path, defaults marked "(Default)".
  std::string config_comments() const;

  // Replaces the value at `path` with one chosen at run time, keeping
  // given(path): CmdStan's seed=-1 becomes the clock seed this way, and
  // still prints "(Default)" when it was not given.
  void settle(const std::string& path, const std::string& value);

  // Resolves `key` (or `key=value`) as CmdStan does: in the innermost open
  // scope first, then outwards. Returns the path found and updates `scopes`.
  std::string resolve(std::vector<std::string>& scopes,
                      const std::string& key) const;

 private:
  std::map<std::string, std::string> given_;
  std::map<std::string, std::string> settled_;  // see settle()
};

enum class Command { Run, Help, Version, Summary, Diagnose };

// Everything one invocation asked for.
struct Invocation {
  Command command = Command::Run;
  std::string program;  // "stanli" or "stanli_run", for messages

  // Run.
  std::string model;
  Arguments args;              // includes data/file, the optional data JSON
  bool sampler_stats = false;  // legacy stdout: prepend the 7 sampler columns
  bool print_summary = false;  // stansummary table and diagnostics to stderr
  bool print_diagnostics = false;  // diagnostics only, to stderr
  bool timings = false;
  std::string timings_json;
  std::string compiler;  // --stanli-compile
  // The seed came from the clock: seed=-1, CmdStan's default.
  bool seed_from_clock = false;

  // Summary and Diagnose.
  std::vector<std::string> csv_files;
  int summary_sig_figs = 0;
  std::vector<double> percentiles;  // empty: 5, 50, 95
  std::string summary_csv;

  // CSV goes to output/file when it is set, and to stdout otherwise, as
  // stanli_run always wrote it.
  bool to_file() const { return !args.text("output/file").empty(); }
};

// CmdStan's seed for seed=-1: the milliseconds since the epoch, cut to 32
// bits.
uint32_t clock_seed();

// Parses argv. Throws UsageError. A run without a seed gets clock_seed()
// here, once, so that every file and every chain of the run records and
// uses the same one.
Invocation parse_command_line(int argc, const char* const* argv,
                              const std::string& program);

std::string usage(const std::string& program);

// "dir/out.csv" for one chain; "dir/out_3.csv", "dir/out_4.csv" for chains
// with ids 3 and 4, as CmdStan names them.
std::string chain_file(const std::string& file, int64_t id, int n_chains);

// CmdStan's model name: the source file's stem with "_model" appended.
std::string model_name(const std::string& model_path);

// Strict number parsing for the command line and CSV metadata.
bool parse_int(const std::string& text, int64_t& out);
bool parse_real(const std::string& text, double& out);

}  // namespace stanli::cli
