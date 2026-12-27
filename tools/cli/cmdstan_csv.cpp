#include "cmdstan_csv.hpp"

#include "../../runtime/src/version.hpp"
#include "../csv_writer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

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

[[noreturn]] [[gnu::noinline]] void throw_bad_csv_width(const std::string& path,
                                                        int64_t line_no,
                                                        size_t got,
                                                        size_t expected) {
  throw std::runtime_error(path + ":" + std::to_string(line_no) + ": " +
                           std::to_string(got) + " values in a row of " +
                           std::to_string(expected) + " columns");
}

[[noreturn]] [[gnu::noinline]] void throw_bad_csv_number(
    const std::string& path, int64_t line_no, const std::string& field) {
  throw std::runtime_error(path + ":" + std::to_string(line_no) + ": '" +
                           field + "' is not a number");
}

[[noreturn]] [[gnu::noinline]] void throw_csv_error(const std::string& msg) {
  throw std::runtime_error(msg);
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
      throw_bad_csv_width(path, line_no, fields.size(), out.names.size());
    for (const auto& f : fields) {
      double v = 0;
      if (!parse_field(f, v)) throw_bad_csv_number(path, line_no, f);
      out.values.push_back(v);
    }
  }
  if (out.names.empty()) throw_csv_error(path + " has no CSV header row");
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
      throw_csv_error(path + ": unreadable num_warmup or thin");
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

namespace {

std::string utc_now() {
  const std::time_t now = std::time(nullptr);
  // One thread reads the clock here, so std::gmtime's shared buffer is safe.
  const std::tm utc = *std::gmtime(&now);
  char when[32];
  std::strftime(when, sizeof when, "%Y-%m-%d %H:%M:%S UTC", &utc);
  return when;
}

// The arguments as the file of chain `id` records them. A run of several
// chains writes one file per chain, so each file's own config JSON
// describes that one chain, as CmdStanPy lays out the runs it starts.
Arguments chain_arguments(const Invocation& inv, int64_t id, bool per_file) {
  Arguments args = inv.args;
  if (id != args.integer("id")) args.set("id", std::to_string(id));
  if (!per_file) return args;
  const std::string method = args.method();
  const std::string chains = "method/" + method + "/num_chains";
  if (method != "sample" && method != "generate_quantities") return args;
  const int64_t n = args.integer(chains);
  if (n <= 1) return args;
  args.set(chains, "1");
  args.set("output/file", chain_file(inv.args.text("output/file"), id, (int)n));
  if (method == "generate_quantities") {
    const std::string fitted = "method/generate_quantities/fitted_params";
    args.set(fitted, chain_file(inv.args.text(fitted), id, (int)n));
  }
  return args;
}

std::string json_string(const std::string& s) {
  std::string out = "\"";
  for (char ch : s) {
    const auto c = (unsigned char)ch;
    if (c == '"' || c == '\\') {
      out += '\\';
      out += ch;
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\t') {
      out += "\\t";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof buf, "\\u%04x", (unsigned)c);
      out += buf;
    } else {
      out += ch;
    }
  }
  return out + "\"";
}

// A real argument as a JSON number: integral values without a decimal
// point, as CmdStan writes them (10000000, not 1e+07).
std::string json_real(const std::string& text) {
  double v = 0;
  if (!parse_real(text, v) || !std::isfinite(v)) return json_string(text);
  if (v == std::floor(v) && std::fabs(v) < 1e15)
    return std::to_string((long long)v);
  // Emit the shortest %.15g/%.16g/%.17g string that round-trips back to v.
  char buf[64];
  for (int digits : {15, 16, 17}) {
    const int n =
        stanli::tooling::format_c_locale_g(buf, sizeof buf, digits, v);
    if (n < 0 || static_cast<size_t>(n) >= sizeof buf) break;
    if (digits == 17) return std::string(buf, static_cast<size_t>(n));
    char* end = nullptr;
    if (std::strtod(buf, &end) == v && end == buf + n)
      return std::string(buf, static_cast<size_t>(n));
  }
  return text;
}

// CmdStan's structured writer: "key" : value members, two spaces a level.
class JsonRecord {
 public:
  JsonRecord() : out_("{") {}
  void begin(const std::string& key) {
    member(key);
    out_ += "{";
    first_.push_back(true);
  }
  void end() {
    // CmdStan breaks the line even in an empty record.
    first_.pop_back();
    out_ += "\n" + indent() + "}";
  }
  void raw(const std::string& key, const std::string& value) {
    member(key);
    out_ += value;
  }
  void text(const std::string& key, const std::string& value) {
    raw(key, json_string(value));
  }
  std::string finish() {
    end();
    return out_ + "\n";
  }

 private:
  void member(const std::string& key) {
    out_ += first_.back() ? "\n" : ",\n";
    first_.back() = false;
    out_ += indent() + json_string(key) + " : ";
  }
  std::string indent() const { return std::string(2 * first_.size(), ' '); }
  std::string out_;
  std::vector<bool> first_{true};
};

// CmdStan's keys that stanli's argument table leaves out, with CmdStan's
// values for them: stanli writes no metric, diagnostic or profile files.
void cmdstan_only_members(const std::string& path, JsonRecord& j) {
  if (path == "method/sample/adapt") {
    j.raw("save_metric", "false");
  } else if (path == "output") {
    j.text("diagnostic_file", "");
    j.text("profile_file", "profile.csv");
  }
}

void json_members(const Arguments& args, const Arg& node,
                  const std::string& path, JsonRecord& j) {
  using Kind = Arg::Kind;
  for (const auto& c : node.children) {
    const std::string p = path.empty() ? c.name : path + "/" + c.name;
    switch (c.kind) {
      case Kind::Group:
        j.begin(c.name);
        json_members(args, c, p, j);
        cmdstan_only_members(p, j);
        j.end();
        break;
      case Kind::Choice: {
        const std::string& chosen = args.text(p);
        j.begin(c.name);
        j.text("value", chosen);
        for (const auto& alt : c.children) {
          if (alt.name != chosen || alt.unvalued) continue;
          j.begin(chosen);
          json_members(args, alt, p + "/" + chosen, j);
          j.end();
        }
        j.end();
        break;
      }
      case Kind::Enum:
        j.begin(c.name);
        j.text("value", args.text(p));
        j.end();
        break;
      case Kind::Int:
        j.raw(c.name, std::to_string(args.integer(p)));
        break;
      case Kind::Real:
        j.raw(c.name, json_real(args.text(p)));
        break;
      case Kind::Bool:
        j.raw(c.name, args.flag(p) ? "true" : "false");
        break;
      case Kind::Text:
        j.text(c.name, args.text(p));
        break;
    }
  }
}

}  // namespace

std::string csv_preamble(const Invocation& inv, int64_t id) {
  const Arguments args = chain_arguments(inv, id, false);
  std::string out =
      "# stan_version_major = 2\n"
      "# stan_version_minor = 40\n"
      "# stan_version_patch = 0\n";
  out += "# model = " + model_name(inv.model) + "\n";
  out += "# start_datetime = " + utc_now() + "\n";
  out += args.config_comments();
  out += "# stanli_version = " STANLI_VERSION "\n";
  return out;
}

std::string config_json_path(const std::string& csv_path) {
  const size_t slash = csv_path.find_last_of("/\\");
  const size_t dot = csv_path.rfind('.');
  // As Python's os.path.splitext: a leading dot starts no extension.
  const size_t start = slash == std::string::npos ? 0 : slash + 1;
  const bool has_ext = dot != std::string::npos && dot > start;
  return (has_ext ? csv_path.substr(0, dot) : csv_path) + "_config.json";
}

std::string config_json(const Invocation& inv, int64_t id) {
  const Arguments args = chain_arguments(inv, id, true);
  JsonRecord j;
  j.text("stan_major_version", "2");
  j.text("stan_minor_version", "40");
  j.text("stan_patch_version", "0");
  j.text("model_name", model_name(inv.model));
  j.text("start_datetime", utc_now());
  json_members(args, cmdstan_arguments(), "", j);
  j.raw("mpi_enabled", "false");
  j.text("stanli_version", STANLI_VERSION);
  return j.finish();
}

void write_config_json(const Invocation& inv, const std::string& csv_path,
                       int64_t id) {
  if (!inv.args.flag("output/save_cmdstan_config")) return;
  OutputFile f(config_json_path(csv_path));
  f.write(config_json(inv, id));
  f.close();
}

std::string format_number(double value, int digits) {
  if (std::isnan(value)) return "nan";
  char buf[64];
  const int n =
      stanli::tooling::format_c_locale_g(buf, sizeof buf, digits, value);
  if (n < 0) return "";
  if (static_cast<size_t>(n) < sizeof buf)
    return std::string(buf, static_cast<size_t>(n));
  std::string out(static_cast<size_t>(n) + 1, '\0');
  stanli::tooling::format_c_locale_g(out.data(), out.size(), digits, value);
  out.resize(static_cast<size_t>(n));
  return out;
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
    char num[64];
    const int n =
        stanli::tooling::format_c_locale_g(num, sizeof num, 6, seconds);
    out += first ? "#  Elapsed Time: " : "#                ";
    if (n > 0 && static_cast<size_t>(n) < sizeof num)
      out.append(num, static_cast<size_t>(n));
    out += " seconds (" + label + ")\n";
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
