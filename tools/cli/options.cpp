#include "options.hpp"

#include <vector>
#include <string>
#include <stdexcept>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <system_error>
#include <utility>

namespace stanli::cli {

namespace {

using Kind = Arg::Kind;

struct ArgDef {
  uint8_t depth;
  Kind kind;
  const char* name;
  const char* fallback;
  uint8_t flags;  // 1 = unvalued, 2 = append L-BFGS controls
  const char* values[3];
};

constexpr uint8_t kUnvalued = 1;
constexpr uint8_t kWithLbfgs = 2;

constexpr ArgDef kLbfgsDefs[] = {
    {0, Kind::Real, "init_alpha", "0.001", 0, {}},
    {0, Kind::Real, "tol_obj", "1e-12", 0, {}},
    {0, Kind::Real, "tol_rel_obj", "10000", 0, {}},
    {0, Kind::Real, "tol_grad", "1e-08", 0, {}},
    {0, Kind::Real, "tol_rel_grad", "1e+07", 0, {}},
    {0, Kind::Real, "tol_param", "1e-08", 0, {}},
    {0, Kind::Int, "history_size", "5", 0, {}},
};

constexpr ArgDef kArgDefs[] = {
    {1, Kind::Choice, "method", "sample", 0, {}},
    {2, Kind::Group, "sample", "", 0, {}},
    {3, Kind::Int, "num_samples", "1000", 0, {}},
    {3, Kind::Int, "num_warmup", "1000", 0, {}},
    {3, Kind::Bool, "save_warmup", "0", 0, {}},
    {3, Kind::Int, "thin", "1", 0, {}},
    {3, Kind::Group, "adapt", "", 0, {}},
    {4, Kind::Bool, "engaged", "1", 0, {}},
    {4, Kind::Real, "gamma", "0.05", 0, {}},
    {4, Kind::Real, "delta", "0.8", 0, {}},
    {4, Kind::Real, "kappa", "0.75", 0, {}},
    {4, Kind::Real, "t0", "10", 0, {}},
    {4, Kind::Int, "init_buffer", "75", 0, {}},
    {4, Kind::Int, "term_buffer", "50", 0, {}},
    {4, Kind::Int, "window", "25", 0, {}},
    {3, Kind::Choice, "algorithm", "hmc", 0, {}},
    {4, Kind::Group, "hmc", "", 0, {}},
    {5, Kind::Choice, "engine", "nuts", 0, {}},
    {6, Kind::Group, "nuts", "", 0, {}},
    {7, Kind::Int, "max_depth", "10", 0, {}},
    {5, Kind::Enum, "metric", "diag_e", 0, {"unit_e", "diag_e", "dense_e"}},
    {5, Kind::Text, "metric_file", "", 0, {}},
    {5, Kind::Real, "stepsize", "1", 0, {}},
    {5, Kind::Real, "stepsize_jitter", "0", 0, {}},
    {4, Kind::Group, "fixed_param", "", kUnvalued, {}},
    {3, Kind::Int, "num_chains", "1", 0, {}},
    {2, Kind::Group, "optimize", "", 0, {}},
    {3, Kind::Choice, "algorithm", "lbfgs", 0, {}},
    {4, Kind::Group, "lbfgs", "", kWithLbfgs, {}},
    {3, Kind::Bool, "jacobian", "0", 0, {}},
    {3, Kind::Int, "iter", "2000", 0, {}},
    {3, Kind::Bool, "save_iterations", "0", 0, {}},
    {2, Kind::Group, "variational", "", 0, {}},
    {3, Kind::Choice, "algorithm", "meanfield", 0, {}},
    {4, Kind::Group, "meanfield", "", 0, {}},
    {4, Kind::Group, "fullrank", "", 0, {}},
    {3, Kind::Int, "iter", "10000", 0, {}},
    {3, Kind::Int, "grad_samples", "1", 0, {}},
    {3, Kind::Int, "elbo_samples", "100", 0, {}},
    {3, Kind::Real, "eta", "1", 0, {}},
    {3, Kind::Group, "adapt", "", 0, {}},
    {4, Kind::Bool, "engaged", "1", 0, {}},
    {4, Kind::Int, "iter", "50", 0, {}},
    {3, Kind::Real, "tol_rel_obj", "0.01", 0, {}},
    {3, Kind::Int, "eval_elbo", "100", 0, {}},
    {3, Kind::Int, "output_samples", "1000", 0, {}},
    // CmdStan runs four paths by default; stanli runs the single path that
    // Stan 2.40 can run safely (see algorithms.hpp).
    {2, Kind::Group, "pathfinder", "", kWithLbfgs, {}},
    {3, Kind::Int, "num_psis_draws", "1000", 0, {}},
    {3, Kind::Int, "num_paths", "1", 0, {}},
    {3, Kind::Bool, "save_single_paths", "0", 0, {}},
    {3, Kind::Bool, "psis_resample", "1", 0, {}},
    {3, Kind::Bool, "calculate_lp", "1", 0, {}},
    {3, Kind::Int, "max_lbfgs_iters", "1000", 0, {}},
    {3, Kind::Int, "num_draws", "1000", 0, {}},
    {3, Kind::Int, "num_elbo_draws", "25", 0, {}},
    {2, Kind::Group, "laplace", "", 0, {}},
    {3, Kind::Text, "mode", "", 0, {}},
    {3, Kind::Bool, "jacobian", "1", 0, {}},
    {3, Kind::Int, "draws", "1000", 0, {}},
    {3, Kind::Bool, "calculate_lp", "1", 0, {}},
    {2, Kind::Group, "generate_quantities", "", 0, {}},
    {3, Kind::Text, "fitted_params", "", 0, {}},
    {3, Kind::Int, "num_chains", "1", 0, {}},
    {1, Kind::Int, "id", "1", 0, {}},
    {1, Kind::Group, "data", "", 0, {}},
    {2, Kind::Text, "file", "", 0, {}},
    {1, Kind::Text, "init", "2", 0, {}},
    // -1: a seed from the clock (clock_seed), as CmdStan does.
    {1, Kind::Group, "random", "", 0, {}},
    {2, Kind::Int, "seed", "-1", 0, {}},
    // save_cmdstan_config: the _config.json file beside the CSV files.
    // CmdStan writes it only when asked; stanli writes it by default, since
    // CmdStanPy 2.0 reads the CSV files through it.
    {1, Kind::Group, "output", "", 0, {}},
    {2, Kind::Text, "file", "", 0, {}},
    {2, Kind::Int, "refresh", "100", 0, {}},
    {2, Kind::Int, "sig_figs", "-1", 0, {}},
    {2, Kind::Bool, "save_cmdstan_config", "1", 0, {}},
    // 0: one thread per chain. stanli's own addition, as is
    // threads_per_chain (0: auto; see stanli_run.cpp).
    {1, Kind::Int, "num_threads", "0", 0, {}},
    {1, Kind::Int, "threads_per_chain", "0", 0, {}},
};

Arg make_arg(const ArgDef& d) {
  Arg out{d.name, d.kind, d.fallback, {}, {}};
  out.unvalued = (d.flags & kUnvalued) != 0;
  for (const char* v : d.values)
    if (v != nullptr) out.values.emplace_back(v);
  if (d.flags & kWithLbfgs) {
    out.children.reserve(sizeof(kLbfgsDefs) / sizeof(kLbfgsDefs[0]));
    for (const ArgDef& l : kLbfgsDefs) out.children.push_back(make_arg(l));
  }
  return out;
}

Arg build_arguments() {
  Arg root{"", Kind::Group, "", {}, {}};
  std::vector<size_t> path;
  for (const ArgDef& d : kArgDefs) {
    path.resize((size_t)(d.depth - 1));
    Arg* parent = &root;
    for (size_t idx : path) parent = &parent->children[idx];
    parent->children.push_back(make_arg(d));
    path.push_back(parent->children.size() - 1);
  }
  return root;
}

std::vector<std::string> split(const std::string& path, char sep) {
  std::vector<std::string> out;
  if (path.empty()) return out;
  size_t start = 0;
  while (true) {
    const size_t at = path.find(sep, start);
    out.push_back(path.substr(start, at - start));
    if (at == std::string::npos) return out;
    start = at + 1;
  }
}

std::string join(const std::string& a, const std::string& b) {
  return a.empty() ? b : a + "/" + b;
}

const Arg* child(const Arg& node, const std::string& name) {
  for (const auto& c : node.children)
    if (c.name == name) return &c;
  return nullptr;
}

const Arg& node_at(const std::string& path) {
  const Arg* node = &cmdstan_arguments();
  for (const auto& part : split(path, '/')) {
    node = child(*node, part);
    if (!node) throw std::logic_error("no CmdStan argument at " + path);
  }
  return *node;
}

std::string leaf(const std::string& path) {
  const size_t at = path.rfind('/');
  return at == std::string::npos ? path : path.substr(at + 1);
}

std::string parent(const std::string& path) {
  const size_t at = path.rfind('/');
  return at == std::string::npos ? "" : path.substr(0, at);
}

bool parse_bool(const std::string& v, bool& out) {
  if (v == "1" || v == "true") return out = true, true;
  if (v == "0" || v == "false") return out = false, true;
  return false;
}

}  // namespace

bool parse_int(const std::string& text, int64_t& out) {
  if (text.empty()) return false;
  errno = 0;
  char* end = nullptr;
  const long long v = std::strtoll(text.c_str(), &end, 10);
  if (errno != 0 || end != text.c_str() + text.size()) return false;
  out = v;
  return true;
}

bool parse_real(const std::string& text, double& out) {
  if (text.empty()) return false;
  errno = 0;
  char* end = nullptr;
  const double v = std::strtod(text.c_str(), &end);
  if (errno == ERANGE || end != text.c_str() + text.size() || !std::isfinite(v))
    return false;
  out = v;
  return true;
}

const Arg& cmdstan_arguments() {
  static const Arg root = build_arguments();
  return root;
}

void Arguments::set(const std::string& path, const std::string& value) {
  const Arg& node = node_at(path);
  const std::string name = leaf(path);
  int64_t i = 0;
  double r = 0;
  bool b = false;
  switch (node.kind) {
    case Kind::Group:
      throw UsageError("'" + name + "' takes no value");
    case Kind::Choice:
      if (!child(node, value)) {
        std::string options;
        for (const auto& c : node.children)
          options += (options.empty() ? "" : ", ") + c.name;
        throw UsageError(name + "=" + value + " is not supported; " + name +
                         " must be one of: " + options);
      }
      break;
    case Kind::Enum: {
      bool known = false;
      std::string options;
      for (const auto& v : node.values) {
        known = known || v == value;
        options += (options.empty() ? "" : ", ") + v;
      }
      if (!known)
        throw UsageError(name + "=" + value + " is not supported; " + name +
                         " must be one of: " + options);
      break;
    }
    case Kind::Int:
      if (!parse_int(value, i))
        throw UsageError(name + " must be an integer, not '" + value + "'");
      break;
    case Kind::Real:
      if (!parse_real(value, r))
        throw UsageError(name + " must be a finite number, not '" + value +
                         "'");
      break;
    case Kind::Bool:
      if (!parse_bool(value, b))
        throw UsageError(name + " must be 0, 1, true or false, not '" + value +
                         "'");
      break;
    case Kind::Text:
      break;
  }
  given_[path] = value;
}

bool Arguments::given(const std::string& path) const {
  return given_.count(path) != 0;
}

const std::string& Arguments::text(const std::string& path) const {
  const auto it = given_.find(path);
  if (it != given_.end()) return it->second;
  const auto settled = settled_.find(path);
  return settled != settled_.end() ? settled->second : node_at(path).fallback;
}

void Arguments::settle(const std::string& path, const std::string& value) {
  if (given(path)) {
    set(path, value);
  } else {
    node_at(path);  // throws for a path outside the tree
    settled_[path] = value;
  }
}

int64_t Arguments::integer(const std::string& path) const {
  int64_t v = 0;
  if (!parse_int(text(path), v))
    throw std::logic_error(path + " is not an integer");
  return v;
}

double Arguments::real(const std::string& path) const {
  double v = 0;
  if (!parse_real(text(path), v))
    throw std::logic_error(path + " is not a number");
  return v;
}

bool Arguments::flag(const std::string& path) const {
  bool v = false;
  if (!parse_bool(text(path), v))
    throw std::logic_error(path + " is not a boolean");
  return v;
}

void Arguments::check_consistent() const {
  for (const auto& [path, value] : given_) {
    const auto parts = split(path, '/');
    const Arg* node = &cmdstan_arguments();
    std::string at;
    for (size_t k = 0; k + 1 < parts.size(); ++k) {
      node = child(*node, parts[k]);
      at = join(at, parts[k]);
      if (node->kind == Kind::Choice && text(at) != parts[k + 1])
        throw UsageError("'" + parts.back() + "' applies to " + parts[k] + "=" +
                         parts[k + 1] + ", but " + parts[k] + " is " +
                         text(at));
    }
  }
}

std::string Arguments::resolve(std::vector<std::string>& scopes,
                               const std::string& key) const {
  for (size_t k = scopes.size(); k-- > 0;) {
    // Breadth first over the scope's active subtree: the shallowest match
    // wins, so `iter` in `variational` is its own iter and not adapt's.
    struct Item {
      const Arg* node;
      std::string path;
    };
    std::deque<Item> queue{{&node_at(scopes[k]), scopes[k]}};
    std::vector<std::string> found;
    while (!queue.empty() && found.empty()) {
      std::deque<Item> next;
      for (const auto& item : queue) {
        for (const auto& c : item.node->children) {
          const std::string path = join(item.path, c.name);
          if (c.name == key) found.push_back(path);
          if (c.kind == Kind::Group) {
            next.push_back({&c, path});
          } else if (c.kind == Kind::Choice) {
            const std::string chosen = text(path);
            next.push_back({child(c, chosen), join(path, chosen)});
          }
        }
      }
      queue = std::move(next);
    }
    if (found.size() > 1) {
      std::string where;
      for (const auto& f : found)
        where += (where.empty() ? "" : " or ") + parent(f);
      throw UsageError("'" + key + "' is ambiguous here (" + where +
                       "); name its section first, as in 'output file=...'");
    }
    if (found.size() == 1) {
      scopes.resize(k + 1);
      if (parent(found[0]) != scopes.back()) scopes.push_back(parent(found[0]));
      return found[0];
    }
  }
  // Not reachable from here: name where it does apply, if anywhere.
  std::vector<std::string> elsewhere;
  const auto search = [&](const auto& self, const Arg& node,
                          const std::string& path) -> void {
    for (const auto& c : node.children) {
      const std::string p = join(path, c.name);
      if (c.name == key && c.kind != Kind::Group) elsewhere.push_back(path);
      self(self, c, p);
    }
  };
  search(search, cmdstan_arguments(), "");
  if (elsewhere.empty()) throw UsageError("unknown argument '" + key + "'");
  std::string where;
  for (const auto& w : elsewhere) where += (where.empty() ? "" : " and ") + w;
  throw UsageError("'" + key + "' does not apply here; it is an argument of " +
                   where);
}

namespace {

void config_lines(const Arguments& args, const Arg& node,
                  const std::string& path, int level, std::string& out) {
  const auto line = [&out](int lvl, const std::string& s) {
    out += "#" + std::string(1 + 2 * lvl, ' ') + s + "\n";
  };
  for (const auto& c : node.children) {
    const std::string p = join(path, c.name);
    const std::string mark = args.given(p) ? "" : " (Default)";
    switch (c.kind) {
      case Kind::Group:
        line(level, c.name);
        config_lines(args, c, p, level + 1, out);
        break;
      case Kind::Choice: {
        const std::string& chosen = args.text(p);
        line(level, c.name + " = " + chosen + mark);
        const Arg* alt = child(c, chosen);
        if (!alt->children.empty()) {
          line(level + 1, chosen);
          config_lines(args, *alt, join(p, chosen), level + 2, out);
        }
        break;
      }
      case Kind::Bool:
        line(level, c.name + " = " + (args.flag(p) ? "true" : "false") + mark);
        break;
      default:
        line(level, c.name + " = " + args.text(p) + mark);
    }
  }
}

}  // namespace

std::string Arguments::config_comments() const {
  std::string out;
  config_lines(*this, cmdstan_arguments(), "", 0, out);
  return out;
}

std::string chain_file(const std::string& file, int64_t id, int n_chains) {
  if (n_chains <= 1) return file;
  const size_t slash = file.find_last_of("/\\");
  const size_t dot = file.rfind('.');
  const bool has_ext =
      dot != std::string::npos && (slash == std::string::npos || dot > slash);
  const std::string stem = has_ext ? file.substr(0, dot) : file;
  const std::string ext = has_ext ? file.substr(dot) : "";
  return stem + "_" + std::to_string(id) + ext;
}

std::string model_name(const std::string& model_path) {
  const size_t slash = model_path.find_last_of("/\\");
  std::string base =
      slash == std::string::npos ? model_path : model_path.substr(slash + 1);
  const size_t dot = base.rfind('.');
  if (dot != std::string::npos && dot > 0) base.resize(dot);
  return base + "_model";
}

std::string usage(const std::string& program) {
  const std::string p = program;
  return "usage:\n"
         "  " +
         p +
         " MODEL.stan [DATA.json] [METHOD] [CMDSTAN ARGS] [FLAGS]\n"
         "  " +
         p +
         " summary FILE.csv... [--sig-figs N] [--percentiles "
         "5,50,95] [--csv-file PATH]\n"
         "  " +
         p +
         " diagnose FILE.csv...\n"
         "  " +
         p +
         " --help | --version\n"
         "\n"
         "MODEL is Stan source (.stan) or stanli's portable MIR (a file\n"
         "starting STANLI6:, as stanli-compile writes). DATA is CmdStan JSON;\n"
         "leave it out for a model with no data. Draws go to stdout as CSV\n"
         "unless an output file is named.\n"
         "\n"
         "METHOD and CmdStan's own arguments, as `./model METHOD ...` takes\n"
         "them:\n"
         "  sample (default)  num_samples= num_warmup= save_warmup= thin=\n"
         "                    num_chains= adapt engaged= delta= gamma= kappa=\n"
         "                    t0= init_buffer= term_buffer= window=\n"
         "                    algorithm=hmc|fixed_param engine=nuts "
         "max_depth=\n"
         "                    metric=diag_e|dense_e|unit_e metric_file=\n"
         "                    stepsize= stepsize_jitter=\n"
         "  optimize          algorithm=lbfgs jacobian= iter= init_alpha=\n"
         "                    tol_obj= tol_rel_obj= tol_grad= tol_rel_grad=\n"
         "                    tol_param= history_size=\n"
         "  variational       algorithm=meanfield|fullrank iter= "
         "grad_samples=\n"
         "                    elbo_samples= eta= adapt engaged= iter=\n"
         "                    tol_rel_obj= eval_elbo= output_samples=\n"
         "  pathfinder        num_paths=1 num_draws= num_elbo_draws=\n"
         "                    max_lbfgs_iters= history_size= init_alpha= "
         "tol_*=\n"
         "                    calculate_lp=\n"
         "  laplace           mode=FILE (optimize CSV or JSON; optimizes "
         "first\n"
         "                    when left out) jacobian= draws= calculate_lp=\n"
         "  generate_quantities fitted_params=FILE.csv\n"
         "  data file=PATH  init=RADIUS|FILE.json  random seed=N  id=N\n"
         "  output file=PATH refresh=N sig_figs=N save_cmdstan_config=0|1\n"
         "  num_threads=N  threads_per_chain=N\n"
         "\n"
         "Without a seed (or with seed=-1) the seed comes from the clock, as\n"
         "in CmdStan; the CSV files and their _config.json record it.\n"
         "\n"
         "With more than one chain, output file=out.csv writes out_ID.csv "
         "for\n"
         "each chain id.\n"
         "\n"
         "Flags (shorter spellings of the same arguments):\n"
         "  --method NAME  --chains N  --warmup N  --samples N  --thin N\n"
         "  --save-warmup  --seed N  --id N  --delta X  --max-depth N\n"
         "  --metric NAME  --metric-file PATH  --stepsize X  --init X|FILE\n"
         "  --init-radius X  --algorithm NAME  --jacobian 0|1  --iter N\n"
         "  --mode PATH  --fitted-params PATH  --data PATH  -o, --output "
         "PATH\n"
         "  --refresh N  --sig-figs N  --num-threads N  --threads-per-chain "
         "N\n"
         "  --samples also sets output_samples (variational), num_draws\n"
         "  (pathfinder) and draws (laplace).\n"
         "\n"
         "stanli's own flags:\n"
         "  --sampler-stats    stdout CSV: add CmdStan's 7 sampler columns\n"
         "                     (files always have them)\n"
         "  --summary          print the posterior summary and diagnostics "
         "to\n"
         "                     stderr\n"
         "  --diagnose         print the convergence diagnostics to stderr\n"
         "  --timings          print prep/sample/output seconds to stderr\n"
         "  --timings-json PATH  write them as JSON\n"
         "  --stanli-compile PATH  the stanli-compile executable to use\n";
}

namespace {

const std::vector<std::string>& method_names() {
  static const std::vector<std::string> names = [] {
    std::vector<std::string> out;
    for (const auto& alt : child(cmdstan_arguments(), "method")->children)
      out.push_back(alt.name);
    return out;
  }();
  return names;
}

bool is_method(const std::string& word) {
  for (const auto& m : method_names())
    if (m == word) return true;
  return false;
}

// Where a --flag's value goes under `method`, or a UsageError.
std::string flag_path(const std::string& flag, const std::string& method) {
  const std::string m = "method/" + method;
  const auto only = [&](std::initializer_list<const char*> methods) {
    std::string names;
    for (const char* name : methods) {
      if (method == name) return;
      names += (names.empty() ? "" : " or ") + std::string(name);
    }
    throw UsageError(flag + " applies to method " + names + ", not " + method);
  };
  const std::string hmc = m + "/algorithm/hmc";
  if (flag == "--seed") return "random/seed";
  if (flag == "--id") return "id";
  if (flag == "--init" || flag == "--init-radius") return "init";
  if (flag == "--output" || flag == "-o") return "output/file";
  if (flag == "--refresh") return "output/refresh";
  if (flag == "--sig-figs") return "output/sig_figs";
  if (flag == "--num-threads") return "num_threads";
  if (flag == "--threads-per-chain") return "threads_per_chain";
  if (flag == "--data") return "data/file";
  if (flag == "--chains") {
    only({"sample", "generate_quantities"});
    return m + "/num_chains";
  }
  if (flag == "--samples") {
    only({"sample", "variational", "pathfinder", "laplace"});
    if (method == "variational") return m + "/output_samples";
    if (method == "pathfinder") return m + "/num_draws";
    if (method == "laplace") return m + "/draws";
    return m + "/num_samples";
  }
  if (flag == "--warmup" || flag == "--thin" || flag == "--save-warmup" ||
      flag == "--delta" || flag == "--max-depth" || flag == "--metric" ||
      flag == "--metric-file" || flag == "--stepsize") {
    only({"sample"});
    if (flag == "--warmup") return m + "/num_warmup";
    if (flag == "--thin") return m + "/thin";
    if (flag == "--save-warmup") return m + "/save_warmup";
    if (flag == "--delta") return m + "/adapt/delta";
    if (flag == "--max-depth") return hmc + "/engine/nuts/max_depth";
    if (flag == "--metric") return hmc + "/metric";
    if (flag == "--metric-file") return hmc + "/metric_file";
    return hmc + "/stepsize";
  }
  if (flag == "--jacobian") {
    only({"optimize", "laplace"});
    return m + "/jacobian";
  }
  if (flag == "--algorithm") {
    only({"sample", "optimize", "variational"});
    return m + "/algorithm";
  }
  if (flag == "--iter") {
    only({"optimize", "variational"});
    return m + "/iter";
  }
  if (flag == "--mode") {
    only({"laplace"});
    return m + "/mode";
  }
  if (flag == "--fitted-params") {
    only({"generate_quantities"});
    return m + "/fitted_params";
  }
  return "";
}

bool is_identifier(const std::string& s) {
  if (s.empty() || std::isdigit((unsigned char)s[0])) return false;
  for (char c : s)
    if (!std::isalnum((unsigned char)c) && c != '_') return false;
  return true;
}

// Whether `name` is a section (`adapt`, `data`, `output`) anywhere in the
// tree. Alternatives of a choice are reached through their choice's value.
bool is_section(const Arg& node, const std::string& name) {
  for (const auto& c : node.children) {
    if (c.kind == Kind::Group && c.name == name) return true;
    if (c.kind == Kind::Group && is_section(c, name)) return true;
    if (c.kind == Kind::Choice)
      for (const auto& alt : c.children)
        if (is_section(alt, name)) return true;
  }
  return false;
}

// Whether `name` names any argument or section in the tree.
bool is_argument_name(const Arg& node, const std::string& name) {
  for (const auto& c : node.children)
    if (c.name == name || is_argument_name(c, name)) return true;
  return false;
}

bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// A word such as `a=b.stan` or `x=1.json` is a file name, not an
// assignment, when the part before '=' is no argument's name and the word
// either names a file that exists or ends in a model or data extension.
bool is_file_word(const std::string& word, const std::string& key) {
  if (is_argument_name(cmdstan_arguments(), key)) return false;
  for (const char* ext : {".stan", ".sexp", ".json"})
    if (ends_with(word, ext)) return true;
  std::error_code ec;
  return std::filesystem::exists(word, ec);
}

bool is_switch(const std::string& flag) {
  return flag == "--save-warmup" || flag == "--sampler-stats" ||
         flag == "--summary" || flag == "--diagnose" || flag == "--timings";
}

bool takes_value(const std::string& flag) {
  for (const char* known : {"--method",
                            "--timings-json",
                            "--stanli-compile",
                            "--seed",
                            "--id",
                            "--init",
                            "--init-radius",
                            "--output",
                            "-o",
                            "--refresh",
                            "--sig-figs",
                            "--num-threads",
                            "--threads-per-chain",
                            "--data",
                            "--chains",
                            "--samples",
                            "--warmup",
                            "--thin",
                            "--delta",
                            "--max-depth",
                            "--metric",
                            "--metric-file",
                            "--stepsize",
                            "--jacobian",
                            "--algorithm",
                            "--iter",
                            "--mode",
                            "--fitted-params"})
    if (flag == known) return true;
  return false;
}

Invocation parse_csv_command(Command command, int argc, const char* const* argv,
                             Invocation inv) {
  inv.command = command;
  const std::string name = command == Command::Summary ? "summary" : "diagnose";
  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    std::string value;
    bool has_value = false;
    if (arg.rfind("--", 0) == 0) {
      const size_t eq = arg.find('=');
      if (eq != std::string::npos) {
        value = arg.substr(eq + 1);
        arg.resize(eq);
        has_value = true;
      }
      for (char& ch : arg)
        if (ch == '_') ch = '-';
    }
    if (arg.size() > 1 && arg[0] == '-') {
      if (command != Command::Summary)
        throw UsageError(name + " takes only CSV files, not " + arg);
      if (!has_value) {
        if (i + 1 >= argc) throw UsageError(arg + " needs a value");
        value = argv[++i];
      }
      if (arg == "--sig-figs" || arg == "-s") {
        int64_t n = 0;
        if (!parse_int(value, n) || n < 1 || n > 18)
          throw UsageError("--sig-figs must be an integer from 1 to 18");
        inv.summary_sig_figs = (int)n;
      } else if (arg == "--percentiles" || arg == "-p") {
        inv.percentiles.clear();
        for (const auto& part : split(value, ',')) {
          double p = 0;
          if (!parse_real(part, p) || p < 0 || p > 100)
            throw UsageError(
                "--percentiles takes numbers from 0 to 100, as in 5,50,95");
          inv.percentiles.push_back(p);
        }
        if (inv.percentiles.empty())
          throw UsageError("--percentiles needs at least one percentile");
      } else if (arg == "--csv-file" || arg == "--csv-filename" ||
                 arg == "-c") {
        inv.summary_csv = value;
      } else {
        throw UsageError("unknown summary option " + arg);
      }
    } else {
      inv.csv_files.push_back(argv[i]);
    }
  }
  if (inv.csv_files.empty())
    throw UsageError(name + " needs at least one CmdStan CSV file");
  return inv;
}

}  // namespace

Invocation parse_command_line(int argc, const char* const* argv,
                              const std::string& program) {
  Invocation inv;
  inv.program = program;
  if (argc < 2) throw UsageError("no model given");
  const std::string first = argv[1];
  if (first == "--help" || first == "-h" || first == "help") {
    inv.command = Command::Help;
    return inv;
  }
  if (first == "--version" || first == "-V" || first == "version") {
    inv.command = Command::Version;
    return inv;
  }
  if (first == "summary")
    return parse_csv_command(Command::Summary, argc, argv, std::move(inv));
  if (first == "diagnose")
    return parse_csv_command(Command::Diagnose, argc, argv, std::move(inv));

  std::vector<std::string> scopes{""};
  std::string data_positional;
  std::vector<std::pair<std::string, std::string>> flags;
  const auto set_method = [&](const std::string& m) {
    if (inv.args.given("method") && inv.args.method() != m)
      throw UsageError("two methods given: " + inv.args.method() + " and " + m);
    inv.args.set("method", m);
    scopes = {"", "method/" + m};
  };
  // --method names the method wherever it appears, so that CmdStan
  // arguments before it resolve under that method.
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    std::string value;
    if (arg == "--method" && i + 1 < argc) {
      value = argv[++i];
    } else if (arg.rfind("--method=", 0) == 0) {
      value = arg.substr(9);
    } else {
      if (takes_value(arg)) ++i;
      continue;
    }
    if (!is_method(value)) throw UsageError("unknown method '" + value + "'");
    set_method(value);
  }

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      inv.command = Command::Help;
      return inv;
    }
    if ((arg.rfind("--", 0) == 0 && arg.size() > 2) || arg == "-o") {
      std::string value;
      bool has_value = false;
      const size_t eq = arg.find('=');
      if (eq != std::string::npos) {
        value = arg.substr(eq + 1);
        arg.resize(eq);
        has_value = true;
      }
      if (arg == "--fast-math")
        throw UsageError(
            "--fast-math was removed; stanli runs in a single accurate "
            "default mode");
      if (arg == "--stanc")
        throw UsageError(
            "--stanc was removed; stanli reads only portable MIR from "
            "stanli-compile or the embedded compiler");
      if (is_switch(arg)) {
        if (has_value) throw UsageError(arg + " takes no value");
      } else if (!takes_value(arg)) {
        throw UsageError("unknown flag " + arg);
      } else if (!has_value) {
        if (i + 1 >= argc) throw UsageError(arg + " needs a value");
        value = argv[++i];
      }
      if (arg == "--sampler-stats") {
        inv.sampler_stats = true;
      } else if (arg == "--summary") {
        inv.print_summary = true;
      } else if (arg == "--diagnose") {
        inv.print_diagnostics = true;
      } else if (arg == "--timings") {
        inv.timings = true;
      } else if (arg == "--timings-json") {
        inv.timings_json = value;
        inv.timings = true;
      } else if (arg == "--stanli-compile") {
        inv.compiler = value;
      } else if (arg == "--method") {
        // Set before this loop.
      } else {
        // Its place in the tree depends on the method, which a later
        // argument may still name.
        flags.emplace_back(arg, arg == "--save-warmup" ? "1" : value);
      }
      continue;
    }
    // key=value only when the key could be an argument's name, so that a
    // file path with '=' in it is still a path.
    const size_t eq = arg.find('=');
    if (eq != std::string::npos && is_identifier(arg.substr(0, eq)) &&
        !is_file_word(arg, arg.substr(0, eq))) {
      const std::string key = arg.substr(0, eq), value = arg.substr(eq + 1);
      if (key == "method") {
        if (!is_method(value))
          throw UsageError("unknown method '" + value + "'");
        set_method(value);
        continue;
      }
      const std::string path = inv.args.resolve(scopes, key);
      inv.args.set(path, value);
      const Arg* node = &cmdstan_arguments();
      for (const auto& part : split(path, '/')) node = child(*node, part);
      if (node->kind == Kind::Choice) scopes.push_back(join(path, value));
      continue;
    }
    if (is_method(arg)) {
      set_method(arg);
      continue;
    }
    if (inv.model.empty()) {
      inv.model = arg;
      continue;
    }
    // A section name opens its scope; anything else is the data file.
    if (is_section(cmdstan_arguments(), arg)) {
      const std::string path = inv.args.resolve(scopes, arg);
      if (node_at(path).kind != Kind::Group)
        throw UsageError("'" + arg + "' needs a value: " + arg + "=...");
      scopes.push_back(path);
      continue;
    }
    if (!data_positional.empty())
      throw UsageError("unexpected argument '" + arg + "'");
    data_positional = arg;
  }

  if (inv.model.empty()) throw UsageError("no model given");
  if (!data_positional.empty()) {
    if (inv.args.given("data/file"))
      throw UsageError("two data files given: " + data_positional + " and " +
                       inv.args.text("data/file"));
    inv.args.set("data/file", data_positional);
  }
  const std::string method = inv.args.method();
  for (const auto& [flag, value] : flags)
    inv.args.set(flag_path(flag, method), value);
  inv.args.check_consistent();
  if (inv.args.integer("random/seed") == -1) {
    inv.args.settle("random/seed", std::to_string(clock_seed()));
    inv.seed_from_clock = true;
  }
  return inv;
}

uint32_t clock_seed() {
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::system_clock::now().time_since_epoch());
  return (uint32_t)ms.count();
}

}  // namespace stanli::cli
