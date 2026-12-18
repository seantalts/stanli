// Reading and writing CmdStan's CSV files.
#pragma once

#include "options.hpp"

#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace stanli::cli {

// One CmdStan CSV file: its `# key = value` configuration, its columns and
// its rows, with the leading rows that are not draws counted separately.
struct CsvDraws {
  std::string path;
  // The first value of each key in the `#` lines, as in "num_warmup" ->
  // "1000". Section names and "(Default)" marks are dropped.
  std::map<std::string, std::string> config;
  std::vector<std::string> names;
  std::vector<double> values;  // row-major, names.size() per row
  // The leading rows that are not draws: saved warmup, or the mean of an
  // ADVI approximation. Always from 0 to n_rows().
  int64_t n_warmup = 0;

  int64_t n_rows() const {
    return names.empty() ? 0 : (int64_t)(values.size() / names.size());
  }
  int64_t n_draws() const { return n_rows() - n_warmup; }
  const double* row(int64_t i) const {
    return values.data() + i * names.size();
  }
  // The index of column `name`, or -1.
  int64_t column(const std::string& name) const;
  std::string config_value(const std::string& key,
                           const std::string& fallback = "") const;
};

// Reads CmdStan's CSV (or stanli_run's comment-free CSV). Throws
// std::runtime_error naming the file and line on anything else.
CsvDraws read_cmdstan_csv(const std::string& path);

// A CSV output file, closed with its write errors checked.
class OutputFile {
 public:
  explicit OutputFile(const std::string& path);
  OutputFile(const OutputFile&) = delete;
  OutputFile& operator=(const OutputFile&) = delete;
  ~OutputFile();
  std::FILE* get() const { return file_; }
  void write(const std::string& text);
  void close();  // throws on a failed write or close

 private:
  std::string path_;
  std::FILE* file_ = nullptr;
};

// The `#` lines that open every CmdStan CSV: Stan's version, the model,
// the start time, every argument (CmdStan's tree), and stanli's version.
// `id` is the chain the file holds. CmdStan writes the first chain's id in
// every file of a run, which leaves readers that key chains by id (cmdstanr)
// one chain's adaptation for all of them; stanli writes each file's own.
std::string csv_preamble(const Invocation& inv, int64_t id);

// CmdStan's _config.json for the CSV file of chain `id`: the same
// arguments as the `#` lines, nested as CmdStan's structured writer nests
// them, with the seed the run used. When a run writes one file per chain,
// each file gets its own config with num_chains=1 and its own output file,
// the layout that CmdStanPy 2.0's from_csv() reads (it cannot read
// CmdStan's single config for several chain files).
std::string config_json(const Invocation& inv, int64_t id);

// "dir/out_3.csv" -> "dir/out_3_config.json".
std::string config_json_path(const std::string& csv_path);

// Writes config_json() beside `csv_path`, unless save_cmdstan_config=0.
void write_config_json(const Invocation& inv, const std::string& csv_path,
                       int64_t id);

// `value` with `digits` significant digits (17: round-trip exact).
std::string format_number(double value, int digits);

// The significant digits for output values: sig_figs, or 17 for its default
// of -1, so that the CSV holds every draw exactly.
int output_digits(const Arguments& args);

// CmdStan's elapsed-time block, for the given phases in order: {"Warm-up",
// 1.2}, {"Sampling", 3.4}, and a "Total" line when there are several.
std::string elapsed_comments(
    const std::vector<std::pair<std::string, double>>& phases);

// The data JSON text named by data/file, or "{}" when no file is given.
std::string read_data_json(const Arguments& args);

std::string read_text_file(const std::string& path);

}  // namespace stanli::cli
