#include "cmdstan_csv.hpp"

#include "../../runtime/src/version.hpp"

// fmt 11.2 uses global malloc/free without including their declarations.
#include <stdlib.h>
#include <fmt/format.h>

#include <utility>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace stanli::cli {

namespace {

std::string trim(const std::string& s) {
  const size_t b = s.find_first_not_of(" \t\r");
  if (b == std::string::npos) return "";
  const size_t e = s.find_last_not_of(" \t\r");
  return s.substr(b, e - b + 1);
}

std::vector<std::string> split_fields(const std::string& line) {
  std::vector<std::string> out;
  size_t start = 0;
  while (true) {
    const size_t at = line.find(',', start);
    out.push_back(trim(line.substr(start, at - start)));
    if (at == std::string::npos) return out;
    start = at + 1;
  }
}

// CmdStan writes nan, inf and -inf; printf may also write -nan.
bool parse_field(const std::string& field, double& out) {
  if (field.empty()) return false;
  char* end = nullptr;
  out = std::strtod(field.c_str(), &end);
  return end == field.c_str() + field.size();
}

}  // namespace

int64_t CsvDraws::column(const std::string& name) const {
  for (size_t i = 0; i < names.size(); ++i)
    if (names[i] == name) return (int64_t)i;
  return -1;
}

std::string CsvDraws::config_value(const std::string& key,
                                   const std::string& fallback) const {
  const auto it = config.find(key);
  return it == config.end() ? fallback : it->second;
}

CsvDraws read_cmdstan_csv(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path);
  CsvDraws out;
  out.path = path;
  std::string line;
  int64_t line_no = 0;
  while (std::getline(in, line)) {
    ++line_no;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (trim(line).empty()) continue;
    if (line[0] == '#') {
      const size_t eq = line.find('=');
      if (eq == std::string::npos) continue;
      const std::string key = trim(line.substr(1, eq - 1));
      std::string value = trim(line.substr(eq + 1));
      const std::string mark = "(Default)";
      if (value.size() >= mark.size() &&
          value.compare(value.size() - mark.size(), mark.size(), mark) == 0)
        value = trim(value.substr(0, value.size() - mark.size()));
      if (!key.empty() && key.find(' ') == std::string::npos)
        out.config.emplace(key, value);
      continue;
    }
    const auto fields = split_fields(line);
    if (out.names.empty()) {
      out.names = fields;
      continue;
    }
    if (fields.size() != out.names.size())
      throw std::runtime_error(path + ":" + std::to_string(line_no) + ": " +
                               std::to_string(fields.size()) +
                               " values in a row of " +
                               std::to_string(out.names.size()) + " columns");
    for (const auto& f : fields) {
      double v = 0;
      if (!parse_field(f, v))
        throw std::runtime_error(path + ":" + std::to_string(line_no) + ": '" +
                                 f + "' is not a number");
      out.values.push_back(v);
    }
  }
  if (out.names.empty())
    throw std::runtime_error(path + " has no CSV header row");
  // Rows that are not draws come first. ADVI writes the mean of its
  // approximation as row 0. NUTS writes ceil(num_warmup / thin) rows of
  // saved warmup; fixed_param has no warmup phase, so it writes none even
  // when save_warmup is set.
  const std::string method = out.config_value("method", "sample");
  const std::string save = out.config_value("save_warmup", "false");
  int64_t leading = 0;
  if (method == "variational") {
    leading = 1;
  } else if (method == "sample" &&
             out.config_value("algorithm", "hmc") != "fixed_param" &&
             (save == "true" || save == "1")) {
    int64_t warmup = 0, thin = 1;
    if (!parse_int(out.config_value("num_warmup", "0"), warmup) ||
        !parse_int(out.config_value("thin", "1"), thin) || warmup < 0 ||
        thin < 1)
      throw std::runtime_error(path + ": unreadable num_warmup or thin");
    // ceil(warmup / thin), written so that it cannot overflow.
    leading = warmup == 0 ? 0 : (warmup - 1) / thin + 1;
  }
  // A file cut short may hold fewer rows than its configuration promises.
  out.n_warmup = std::clamp<int64_t>(leading, 0, out.n_rows());
  return out;
}

OutputFile::OutputFile(const std::string& path) : path_(path) {
  file_ = std::fopen(path.c_str(), "wb");
  if (!file_) throw std::runtime_error("cannot write " + path);
}

OutputFile::~OutputFile() {
  if (file_) std::fclose(file_);
}

void OutputFile::write(const std::string& text) {
  if (std::fwrite(text.data(), 1, text.size(), file_) != text.size())
    throw std::runtime_error("write to " + path_ + " failed");
}

void OutputFile::close() {
  std::FILE* f = file_;
  file_ = nullptr;
  // Two statements, so that ferror reads the stream before fclose ends it.
  const bool write_failed = std::ferror(f) != 0;
  const bool close_failed = std::fclose(f) != 0;
  if (write_failed || close_failed)
    throw std::runtime_error("write to " + path_ + " failed");
}

std::string csv_preamble(const Invocation& inv, int64_t id) {
  Arguments args = inv.args;
  if (id != args.integer("id")) args.set("id", std::to_string(id));
  const std::time_t now = std::time(nullptr);
  // One thread reads the clock here, so std::gmtime's shared buffer is safe.
  const std::tm utc = *std::gmtime(&now);
  char when[32];
  std::strftime(when, sizeof when, "%Y-%m-%d %H:%M:%S UTC", &utc);
  std::string out =
      "# stan_version_major = 2\n"
      "# stan_version_minor = 40\n"
      "# stan_version_patch = 0\n";
  out += "# model = " + model_name(inv.model) + "\n";
  out += "# start_datetime = " + std::string(when) + "\n";
  out += args.config_comments();
  out += "# stanli_version = " STANLI_VERSION "\n";
  return out;
}

std::string format_number(double value, int digits) {
  if (std::isnan(value)) return "nan";
  return fmt::format("{:.{}g}", value, digits);
}

int output_digits(const Arguments& args) {
  const int64_t sig_figs = args.integer("output/sig_figs");
  return sig_figs < 0 ? 17 : (int)sig_figs;
}

std::string elapsed_comments(
    const std::vector<std::pair<std::string, double>>& phases) {
  std::string out = "# \n";
  double total = 0;
  bool first = true;
  const auto line = [&](double seconds, const std::string& label) {
    out += fmt::format("# {}{:g} seconds ({})\n",
                       first ? " Elapsed Time: " : "               ", seconds,
                       label);
    first = false;
  };
  for (const auto& [label, seconds] : phases) {
    line(seconds, label);
    total += seconds;
  }
  if (phases.size() > 1) line(total, "Total");
  return out + "# \n";
}

std::string read_text_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path);
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

std::string read_data_json(const Arguments& args) {
  const std::string& file = args.text("data/file");
  return file.empty() ? "{}" : read_text_file(file);
}

}  // namespace stanli::cli
