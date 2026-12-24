// Reference driver: compiled per model against CmdStan's generated .hpp
// (passed via -include). Evaluates log_prob_propto_jacobian (the sampling
// semantics; stanli lowers ~ statements propto with matched activity) and
// its gradient at the deterministic stanli_check point.
//
// With --status-json PATH, emits the unified JSON-lines protocol (one flushed
// record per line) and leaves stdout strictly for model print() output.
// Without --status-json, prints the human-readable stdout lines:
//   OK <lp> <g0> <g1> ...
//   EVAL_FAIL <what>             log_prob or its gradient threw
//   DATA_FAIL <what>             the model constructor threw; exit 1
//   WANAMES <n0,n1,...>          write_array columns (tparams + gqs)
//   WAVALS <v0> <v1> ...         their values at the same point
// With `--points N,N,...` each listed point runs in sequence (under human
// mode prefixed by `POINT <k>`).
#include <stan/io/json/json_data.hpp>
#include <stan/model/model_base.hpp>
#include <stan/services/util/create_rng.hpp>
#include <stan/math.hpp>

#include "check_protocol.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

// Provided by the generated model translation unit.
stan::model::model_base& new_model(stan::io::var_context& data_context,
                                   unsigned int seed, std::ostream* msg_stream);

using stanli::check_protocol::eval_point;
using stanli::check_protocol::format_real;
using stanli::check_protocol::json_escape;
using stanli::check_protocol::one_line;
using stanli::check_protocol::parse_points;

static const char* error_kind(const std::exception& e) {
  if (dynamic_cast<const std::domain_error*>(&e)) return "domain_error";
  if (dynamic_cast<const std::out_of_range*>(&e)) return "out_of_range";
  if (dynamic_cast<const std::invalid_argument*>(&e)) return "invalid_argument";
  return "runtime_error";
}

struct StatusWriter {
  std::FILE* file = nullptr;
  bool open(const std::string& path) {
    file = std::fopen(path.c_str(), "w");
    return file != nullptr;
  }
  bool is_open() const { return file != nullptr; }
  void write_line(const std::string& line) {
    if (!file) return;
    std::fprintf(file, "%s\n", line.c_str());
    std::fflush(file);
  }
  ~StatusWriter() {
    if (file) std::fclose(file);
  }
};

static std::string json_string_array(const std::vector<std::string>& items) {
  std::string out = "[";
  for (size_t i = 0; i < items.size(); ++i) {
    if (i > 0) out += ',';
    out += json_escape(items[i]);
  }
  out += ']';
  return out;
}

static int eval_at(stan::model::model_base& model, int variant, bool multi,
                   StatusWriter& status) {
  const auto msg = [multi](const std::string& s) {
    return multi ? one_line(s) : s;
  };
  const int64_t n = static_cast<int64_t>(model.num_params_r());
  std::vector<std::string> lp_grad;
  try {
    Eigen::Matrix<stan::math::var, -1, 1> q(n);
    for (int64_t i = 0; i < n; ++i) q(i) = eval_point(i, variant);

    stan::math::var lp = model.log_prob_propto_jacobian(q, &std::cerr);
    lp.grad();
    lp_grad.reserve(static_cast<size_t>(n) + 1);
    lp_grad.push_back(format_real(lp.val()));
    for (int64_t i = 0; i < n; ++i) lp_grad.push_back(format_real(q(i).adj()));
    if (!status.is_open()) {
      std::printf("OK");
      for (const auto& s : lp_grad) std::printf(" %s", s.c_str());
      std::printf("\n");
    }
  } catch (const std::exception& e) {
    stan::math::recover_memory();
    if (!status.is_open()) {
      std::printf("EVAL_FAIL %s\n", msg(e.what()).c_str());
    } else {
      status.write_line(
          "{\"record\":\"point\",\"point\":" + std::to_string(variant) +
          ",\"ok\":false,\"error\":" + json_escape(error_kind(e)) +
          ",\"message\":" + json_escape(e.what()) + "}");
    }
    return 1;
  }
  stan::math::recover_memory();

  // write_array at the same point: every CSV column (constrained params,
  // transformed parameters, generated quantities). The RNG stream matches
  // stanli_check --wa-values and BridgeStan's public RNG contract exactly:
  // Stan's current engine, seeded through create_rng(seed, chain=0).
  std::string wa_json;
  try {
    std::vector<std::string> names;
    model.constrained_param_names(names, true, true);
    Eigen::VectorXd qd(n);
    for (int64_t i = 0; i < n; ++i) qd(i) = eval_point(i, variant);
    stan::rng_t rng = stan::services::util::create_rng(1234, 0);
    Eigen::VectorXd vars;
    model.write_array(rng, qd, vars, true, true, &std::cerr);
    std::vector<std::string> vals;
    vals.reserve(static_cast<size_t>(vars.size()));
    int64_t bad = 0;
    for (int64_t i = 0; i < vars.size(); ++i) {
      if (!std::isfinite(vars(i))) ++bad;
      vals.push_back(format_real(vars(i)));
    }
    if (status.is_open()) {
      wa_json = ",\"wa\":{\"names\":" + json_string_array(names) +
                ",\"values\":" + json_string_array(vals) +
                "},\"write_array\":{\"ok\":true,\"columns\":" +
                std::to_string(names.size()) +
                ",\"values\":" + std::to_string(vals.size()) +
                ",\"nonfinite\":" + std::to_string(bad) + "}";
    } else {
      std::string joined;
      for (const auto& s : names) {
        if (!joined.empty()) joined += ',';
        joined += s;
      }
      std::printf("WANAMES %s\n", joined.c_str());
      std::printf("WAVALS");
      for (const auto& s : vals) std::printf(" %s", s.c_str());
      std::printf("\n");
    }
  } catch (const std::exception& e) {
    if (status.is_open()) {
      wa_json = ",\"write_array\":{\"ok\":false,\"error\":" +
                json_escape(error_kind(e)) +
                ",\"message\":" + json_escape(e.what()) + "}";
    } else {
      std::printf("WANAMES FAIL %s\n", msg(e.what()).c_str());
      std::printf("WAVALS FAIL\n");
    }
  }
  if (status.is_open()) {
    status.write_line(
        "{\"record\":\"point\",\"point\":" + std::to_string(variant) +
        ",\"ok\":true,\"lp_grad\":" + json_string_array(lp_grad) + wa_json +
        "}");
  }
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: ref_driver data.json [point | --point N | --points "
                 "N,N,...] [--status-json PATH]\n");
    return 2;
  }
  int variant = 0;
  std::vector<int> points;
  std::string status_path;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--points" && i + 1 < argc) {
      if (!parse_points(argv[++i], &points)) {
        std::fprintf(stderr, "ref_driver: bad --points list\n");
        return 2;
      }
    } else if (a == "--point" && i + 1 < argc) {
      variant = std::atoi(argv[++i]);
    } else if (a == "--status-json" && i + 1 < argc) {
      status_path = argv[++i];
    } else if (a == "--points" || a == "--point" || a == "--status-json") {
      std::fprintf(stderr, "ref_driver: %s needs a value\n", a.c_str());
      return 2;
    } else if (a.rfind("--", 0) == 0) {
      std::fprintf(stderr, "ref_driver: unknown option '%s'\n", a.c_str());
      return 2;
    } else {
      variant = std::atoi(argv[i]);
    }
  }
  StatusWriter status;
  if (!status_path.empty() && !status.open(status_path)) {
    std::fprintf(stderr, "ref_driver: cannot write status file %s\n",
                 status_path.c_str());
    return 2;
  }
  std::ifstream f(argv[1]);
  stan::model::model_base* model = nullptr;
  try {
    stan::json::json_data data(f);
    model = &new_model(data, 1, &std::cerr);
  } catch (const std::exception& e) {
    if (status.is_open()) {
      status.write_line(
          "{\"record\":\"compile\",\"ok\":false,\"stage\":\"data\",\"error\":" +
          json_escape(error_kind(e)) + ",\"message\":" + json_escape(e.what()) +
          "}");
    } else {
      std::printf("DATA_FAIL %s\n", one_line(e.what()).c_str());
    }
    return 1;
  }
  status.write_line("{\"record\":\"compile\",\"ok\":true}");

  if (points.empty()) return eval_at(*model, variant, false, status);
  for (int k : points) {
    if (!status.is_open()) std::printf("POINT %d\n", k);
    eval_at(*model, k, true, status);
    std::fflush(stdout);
  }
  return 0;
}
