#include <stanli/capi.h>

#include <stanli/algorithms.hpp>
#include <stanli/compile.hpp>
#include <stanli/debug_switch.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/execution_report.hpp>
#include <stanli/function.hpp>
#include <stanli/diagnose.hpp>
#include <stanli/estimate.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/mir_decode.hpp>
#include <stanli/nuts.hpp>
#include <stanli/optable.hpp>
#include <stanli/parfor_loop.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/rejection.hpp>
#include <stanli/row_kernel.hpp>
#include <stanli/walnuts.hpp>
#include <stanli/rng_draw.hpp>
#include <stanli/laplace.hpp>
#include <stanli/sparse_factor.hpp>
#include <stanli/whiten.hpp>

#include "build_id.hpp"
#include "mir_tuples.hpp"
#include "copy_doubles.hpp"
#include "data_document.hpp"
#include "rapidjson.hpp"
#include "service_poll.hpp"
#include "x87_control.hpp"

#include <algorithm>
#include <cctype>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <limits>
#include <memory>
#include <mutex>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace {

void put_err(char* err, size_t err_len, const char* what) {
  if (err == nullptr || err_len == 0) return;
  std::strncpy(err, what, err_len - 1);
  err[err_len - 1] = '\0';
}

// Exception barrier for extern "C" entry points. Catches detail::Interrupted
// (which does not derive from std::exception), std::exception, and anything
// else so no C++ exception can ever cross the C ABI.
template <typename R, typename Body>
R guarded(char* err, size_t err_len, R fail_val, Body&& body) noexcept {
  try {
    return body();
  } catch (const stanli::detail::Interrupted&) {
    put_err(err, err_len, "interrupted");
    return fail_val;
  } catch (const std::exception& e) {
    put_err(err, err_len, e.what());
    return fail_val;
  } catch (...) {
    put_err(err, err_len, "unexpected internal error");
    return fail_val;
  }
}

template <typename R, typename Body>
R guarded_interruptible(char* err, size_t err_len, R fail_val, int* interrupted,
                        Body&& body) noexcept {
  try {
    return body();
  } catch (const stanli::detail::Interrupted&) {
    if (interrupted != nullptr) *interrupted = 1;
    return R{};
  } catch (const std::exception& e) {
    put_err(err, err_len, e.what());
    return fail_val;
  } catch (...) {
    put_err(err, err_len, "unexpected internal error");
    return fail_val;
  }
}

// Argument rules for every entry point, with one wording. The first broken
// rule wins.
class Rules {
 public:
  void at_least(const char* name, int64_t v, int64_t lo) {
    if (v < lo)
      fail(std::string(name) + " must be an integer >= " + std::to_string(lo));
  }
  void positive(const char* name, double v) {
    if (!(v > 0 && std::isfinite(v)))
      fail(std::string(name) + " must be a finite number > 0");
  }
  void init_radius(double r) {
    if (!(std::isfinite(r) && r >= 0))
      fail("init_radius must be a finite number >= 0");
  }
  // CmdStan accepts id 0. Chain c of a run uses chain_id + c.
  void chain_ids(int chain_id, int chains) {
    at_least("chain_id", chain_id, 0);
    if ((int64_t)chain_id + chains - 1 > std::numeric_limits<int>::max())
      fail("chain_id + chains - 1 must not exceed 2147483647");
  }
  void require(bool ok, const char* message) {
    if (!ok) fail(message);
  }
  bool ok() const { return problem_.empty(); }
  const std::string& problem() const { return problem_; }
  // 0 when every rule held; else 1 with the first problem in err.
  int report(char* err, size_t err_len) const {
    if (ok()) return 0;
    put_err(err, err_len, problem_.c_str());
    return 1;
  }

 private:
  void fail(std::string what) {
    if (problem_.empty()) problem_ = std::move(what);
  }
  std::string problem_;
};

int64_t scalar_column_start(
    const std::vector<stanli::CompiledModel::ParamView>& columns,
    size_t view_start) {
  int64_t start = 0;
  for (size_t i = 0; i < view_start && i < columns.size(); ++i)
    start += columns[i].len;
  return start;
}

}  // namespace

struct CompilerMessage {
  stanli_compiler_message_kind kind;
  std::string text;
};

struct Variable {
  std::string name;
  std::vector<int64_t> dims;
  std::vector<std::string> annotations;
};

// Scalar element views of one variable (`a[i, j]` written per element) join
// into one variable when they cover its shape in CmdStan's column order,
// first index fastest; the dims are the largest index at each position.
// Anything else stays one variable per view.
std::vector<Variable> variables_of(
    const std::vector<stanli::CompiledModel::ParamView>& views) {
  auto scalar_element = [](const stanli::CompiledModel::ParamView& v) {
    return !v.index.empty() && v.shape().empty();
  };
  std::vector<Variable> out;
  for (size_t i = 0; i < views.size();) {
    const auto& first = views[i];
    size_t end = i + 1;
    if (scalar_element(first)) {
      while (end < views.size() && scalar_element(views[end]) &&
             views[end].variable == first.variable &&
             views[end].index.size() == first.index.size())
        ++end;
      std::vector<int64_t> dims(first.index.size(), 0);
      for (size_t j = i; j < end; ++j)
        for (size_t d = 0; d < dims.size(); ++d)
          dims[d] = std::max(dims[d], views[j].index[d]);
      bool column_order = true;
      for (size_t j = i; j < end && column_order; ++j) {
        int64_t q = (int64_t)(j - i);
        for (size_t d = 0; d < dims.size(); ++d) {
          column_order = column_order && views[j].index[d] == q % dims[d] + 1;
          q /= dims[d];
        }
        column_order = column_order && q == 0;
      }
      int64_t count = 1;
      for (int64_t d : dims) count *= d;
      if (column_order && count == (int64_t)(end - i)) {
        out.push_back({first.variable, std::move(dims)});
        i = end;
        continue;
      }
      end = i + 1;
    }
    out.push_back({first.name, first.shape()});
    i = end;
  }
  return out;
}

void annotate(
    std::vector<Variable>& vars,
    const std::vector<std::pair<std::string, std::vector<std::string>>>&
        annotations) {
  for (Variable& var : vars)
    for (const auto& entry : annotations)
      if (entry.first == var.name) var.annotations = entry.second;
}

struct stanli_compilation {
  std::optional<std::string> mir;
  std::string error;
  std::vector<CompilerMessage> messages;
};

struct stanli_model {
  stanli::CompiledModel cm;  // graph moved out into ex
  // Declared before ex so the executor dies before its borrowed team.
  std::unique_ptr<stanli::ReduceExecutionContext> reduce_team;
  int threads_per_chain = 1;
  // threads_per_chain was STANLI_THREADS_PER_CHAIN_AUTO: the model was
  // lowered as for one thread, and stanli_sample may give each chain spare
  // cores for its outlined loops (parfor_loop.hpp).
  bool threads_auto = false;
  int reduce_sum_count = 0;
  // Row-separable kernel calls that log_prob cuts into chunks.
  int row_chunk_count = 0;
  // Auto-parallelized kParallelSafe For loops outlined into OP_PAR_FOR.
  int parfor_count = 0;
  // Whether a chain's team could run anything: a reduce_sum, or a chunked
  // row kernel / outlined parfor loop with threads_per_chain > 1.
  bool wants_team() const {
    return reduce_sum_count > 0 ||
           (threads_per_chain > 1 && (row_chunk_count > 0 || parfor_count > 0));
  }
  std::vector<std::string> reduce_sum_fallbacks;
  bool has_print = false;
  std::unique_ptr<stanli::Executor> ex;
  // What compile_model needs to lower log_prob again without the Jacobian
  // (CmdStan's jacobian = false). Kept only for a model with Jacobian
  // terms, and only until the first call that asks for that program; a
  // whitening shares its model's.
  struct Source {
    std::string mir_text;
    stanli::DataMap data;
    uint32_t seed = 1;
    stanli::CompileOptions options;
  };
  std::shared_ptr<const Source> source;
  // log_prob without the Jacobian, compiled by the first call that asks.
  // A failed compile leaves its message in no_jacobian_error, so later
  // calls report it rather than compile again.
  mutable std::mutex no_jacobian_mu;
  std::unique_ptr<stanli::Executor> ex_no_jacobian;
  std::string no_jacobian_error;
  // The log_prob executor for CmdStan's jacobian flag. A model without
  // Jacobian terms has one executor for both. Compiling again with the
  // same source and seed gives transformed data the same draws.
  stanli::Executor& executor(bool jacobian) {
    if (ex->model().has_jacobian_setting(jacobian)) return *ex;
    std::lock_guard<std::mutex> lock(no_jacobian_mu);
    if (ex_no_jacobian) return *ex_no_jacobian;
    if (!no_jacobian_error.empty()) throw std::runtime_error(no_jacobian_error);
    if (!source)
      throw std::logic_error(
          "the model kept no source to compile without the Jacobian");
    // Either way the source is no longer needed: drop it so the data and
    // MIR text are not retained for the life of the handle.
    std::shared_ptr<const Source> src = std::move(source);
    try {
      stanli::CompileOptions options = src->options;
      options.include_jacobian = false;
      stanli::ModelProgram program =
          stanli::compile_model(src->mir_text, src->data, src->seed, options)
              .program;
      if (whiten) program = stanli::whiten_program(program, whiten);
      ex_no_jacobian = std::make_unique<stanli::Executor>(std::move(program));
      if (reduce_team) ex_no_jacobian->set_reduce_context(reduce_team.get());
    } catch (const std::exception& e) {
      no_jacobian_error = e.what();
      if (no_jacobian_error.empty())
        no_jacobian_error = "compiling without the Jacobian failed";
      throw;
    }
    return *ex_no_jacobian;
  }
  std::vector<std::string> flat_names;  // constrained, flattened
  int64_t n_con = 0;
  // write_array: a second executor over the forward-only write_array
  // graph, which runs as one StanLIR program.
  std::unique_ptr<stanli::Executor> wa_ex;
  std::vector<stanli::CompiledModel::ParamView> wa_cols;
  std::vector<std::string> wa_names;  // CSV order, flattened
  int64_t wa_n = 0;
  int64_t wa_gq_start = 0;
  // The stream stanli_wa_seed sets and stanli_wa_row draws from. This ABI
  // names one stream per model, so the model holds it; callers wanting a
  // stream per thread copy the write_array Executor and pass their own
  // WaRng to run_forward_only.
  // Seeded rather than default-constructed so a caller who never calls
  // stanli_wa_seed still gets the same rows every run.
  stanli::WaRng wa_rng{1};
  std::vector<CompilerMessage> compiler_messages;
  std::vector<Variable> con_vars, wa_vars;
  // Identifies the model and data for resume records; see model_new.
  uint64_t resume_hash = 0;
  // Set when this model is a whitening of another: its unconstrained vector
  // is z, and the graphs above already map z to the original coordinates.
  std::shared_ptr<const stanli::WhitenSpec> whiten;
};

namespace {

using stanli::copy_doubles;

void constrained_row(stanli::Executor& ex, const stanli::CompiledModel& cm,
                     const double* q, double* out) {
  copy_doubles(ex.params_data(), q, ex.n_params());
  ex.run_forward_only();
  int64_t at = 0;
  for (const auto& v : cm.views) {
    const double* p = std::as_const(ex).value_ptr(v.slot);
    for (int64_t i = 0; i < v.len; ++i) out[at++] = p[v.storage_index(i)];
  }
}

// The output row of every entry point: the write_array columns when the
// model has a generate_quantities section, the constrained parameters
// otherwise.
int64_t row_width(const stanli_model& m) {
  return m.wa_n > 0 ? m.wa_n : m.n_con;
}

const std::vector<std::string>& row_names(const stanli_model& m) {
  return m.wa_n > 0 ? m.wa_names : m.flat_names;
}

// One output row at unconstrained q, drawing generated quantities from the
// caller's stream. `ex` is a main executor and `wa_ex` a write_array one
// (null when the model has none). Throws what the evaluation throws.
void write_row(const stanli_model& m, stanli::Executor& ex,
               stanli::Executor* wa_ex, const double* q, double* out,
               stanli::WaRng& rng) {
  if (wa_ex) {
    copy_doubles(wa_ex->params_data(), q, wa_ex->n_params());
    wa_ex->run_forward_only(stanli::EvalState{&rng});
    int64_t at = 0;
    for (const auto& col : m.wa_cols) {
      const double* p = std::as_const(*wa_ex).value_ptr(col.slot);
      for (int64_t i = 0; i < col.len; ++i) out[at++] = p[i];
    }
  } else {
    constrained_row(ex, m.cm, q, out);
  }
}

template <typename T>
bool read_sized_opts(const T* src, T* dst, void (*init_fn)(T*),
                     const char* type_name, char* err, size_t err_len) {
  if (src == nullptr) {
    init_fn(dst);
    return true;
  }
  const size_t sz = src->struct_size;
  if (sz < sizeof(size_t)) {
    put_err(err, err_len,
            (std::string("invalid struct_size in ") + type_name).c_str());
    return false;
  }
  if (sz > sizeof(T)) {
    put_err(err, err_len,
            (std::string("struct_size exceeds runtime size of ") + type_name)
                .c_str());
    return false;
  }
  std::memset(dst, 0, sizeof(T));
  std::memcpy(dst, src, sz);
  dst->struct_size = sizeof(T);
  return true;
}

bool read_callbacks(const stanli_run_callbacks* src, stanli_run_callbacks* dst,
                    char* err, size_t err_len) {
  if (!read_sized_opts(src, dst, stanli_run_callbacks_init,
                       "stanli_run_callbacks", err, err_len))
    return false;
  if (dst->interrupted != nullptr) *dst->interrupted = 0;
  return true;
}

template <typename T>
bool check_report_size(const T* dst, size_t count, size_t* out_stride,
                       const char* type_name, char* err, size_t err_len) {
  if (dst == nullptr || count == 0) {
    if (out_stride != nullptr) *out_stride = 0;
    return true;
  }
  const size_t stride = dst->struct_size;
  if (stride < sizeof(size_t) || stride > sizeof(T) ||
      (count > 1 && stride > SIZE_MAX / count)) {
    put_err(err, err_len,
            (std::string("invalid struct_size in ") + type_name).c_str());
    return false;
  }
  const auto* base = reinterpret_cast<const unsigned char*>(dst);
  for (size_t i = 1; i < count; ++i) {
    size_t sz = 0;
    std::memcpy(&sz, base + i * stride, sizeof(size_t));
    if (sz != stride) {
      put_err(
          err, err_len,
          (std::string("inconsistent struct_size in ") + type_name).c_str());
      return false;
    }
  }
  if (out_stride != nullptr) *out_stride = stride;
  return true;
}

bool ir_program_has_print(const stanli::ir::StanLirProgram* prog, int depth) {
  if (prog == nullptr || prog->module == nullptr || depth > 16) return false;
  const auto& mod = *prog->module;
  for (size_t i = 0; i < mod.num_ops(); ++i)
    if (mod.op(stanli::ir::OpId{(uint32_t)i}).kind == stanli::ir::OpKind::Print)
      return true;
  for (const auto& site : mod.sites) {
    const stanli::SitePayload p = stanli::inspect_site_payload(site, depth);
    if (ir_program_has_print(p.callback_program, depth + 1)) return true;
    for (const auto& child : p.children)
      if (ir_program_has_print(child.program, depth + 1)) return true;
  }
  return false;
}

bool program_has_print(const stanli::ModelProgram& mp) {
  return ir_program_has_print(mp.program.get(), 0);
}

// The model, its log sink and its interrupt poll, as the algorithms see them.
stanli::AlgorithmHost algorithm_host(stanli_model* m, stanli_log_cb log,
                                     void* log_user, stanli_sample_poll_cb poll,
                                     void* poll_user) {
  stanli::AlgorithmHost host;
  host.names = row_names(*m);
  host.row = [m](const double* q, double* out, stanli::WaRng& rng) {
    write_row(*m, *m->ex, m->wa_ex.get(), q, out, rng);
  };
  if (log != nullptr)
    host.log = [log, log_user](int level, const std::string& text) {
      log((int32_t)level, text.c_str(), log_user);
    };
  if (poll != nullptr)
    host.poll = [poll, poll_user] { return poll(poll_user) != 0; };
  return host;
}

// Shared tail of the algorithm entry points: 0 with the interrupt flag, or
// the failure and its message.
int algorithm_status(const stanli::AlgorithmResult& r, int* interrupted,
                     char* err, size_t err_len, const char* what) {
  if (r.interrupted) {
    if (interrupted != nullptr) *interrupted = 1;
    return 0;
  }
  if (r.return_code != 0)
    put_err(err, err_len, r.message.empty() ? what : r.message.c_str());
  return r.return_code;
}

stanli::PathfinderRunConfig pathfinder_config(const stanli_pathfinder_opts& o) {
  stanli::PathfinderRunConfig cfg;
  cfg.seed = o.seed;
  cfg.chain_id = o.chain_id;
  cfg.num_paths = o.num_paths;
  cfg.num_draws = o.num_draws;
  cfg.num_psis_draws = o.num_psis_draws;
  cfg.num_elbo_draws = o.num_elbo_draws;
  cfg.max_lbfgs_iters = o.max_lbfgs_iters;
  cfg.history_size = o.history_size;
  cfg.init_alpha = o.init_alpha;
  cfg.tol_obj = o.tol_obj;
  cfg.tol_rel_obj = o.tol_rel_obj;
  cfg.tol_grad = o.tol_grad;
  cfg.tol_rel_grad = o.tol_rel_grad;
  cfg.tol_param = o.tol_param;
  cfg.init_radius = o.init_radius;
  cfg.inits = o.inits;
  cfg.psis_resample = o.psis_resample != 0;
  cfg.calculate_lp = o.calculate_lp != 0;
  cfg.refresh = o.refresh;
  return cfg;
}

// FNV-1a, 64-bit.
struct Fnv1a {
  uint64_t h = 0xcbf29ce484222325ull;
  void add(const void* data, size_t len) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < len; ++i) {
      h ^= p[i];
      h *= 0x100000001b3ull;
    }
  }
  void add_string(const char* text) {
    const std::string s = text != nullptr ? text : "";
    const uint64_t len = s.size();
    add(&len, sizeof len);
    add(s.data(), s.size());
  }
};

// A resume record, little-endian:
//   0  "stlr"            4  u32 version
//   8  u64 n_unconstrained
//  16  u64 model and data hash
//  24  u64 post-warmup transitions so far
//  32  f64 step size
//  40  u64 RNG state words, then f64 position values
constexpr uint32_t kResumeVersion = 1;
constexpr size_t kResumeHeader = 40;

size_t resume_size(int64_t n) {
  return kResumeHeader + 8 * stanli::rng_state_words() + 8 * (size_t)n;
}

void put_u64(uint8_t* at, uint64_t v) {
  for (int i = 0; i < 8; ++i) at[i] = (uint8_t)(v >> (8 * i));
}

uint64_t get_u64(const uint8_t* at) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= (uint64_t)at[i] << (8 * i);
  return v;
}

void put_f64(uint8_t* at, double v) {
  uint64_t bits;
  std::memcpy(&bits, &v, sizeof bits);
  put_u64(at, bits);
}

double get_f64(const uint8_t* at) {
  const uint64_t bits = get_u64(at);
  double v;
  std::memcpy(&v, &bits, sizeof v);
  return v;
}

void write_resume(uint8_t* out, const stanli_model& m, int64_t transitions,
                  const stanli::ChainState& state) {
  const uint64_t magic_and_version = (uint64_t)'s' | (uint64_t)'t' << 8 |
                                     (uint64_t)'l' << 16 | (uint64_t)'r' << 24 |
                                     (uint64_t)kResumeVersion << 32;
  put_u64(out, magic_and_version);
  put_u64(out + 8, (uint64_t)state.q.size());
  put_u64(out + 16, m.resume_hash);
  put_u64(out + 24, (uint64_t)transitions);
  put_f64(out + 32, state.step_size);
  uint8_t* at = out + kResumeHeader;
  for (uint64_t w : state.rng) {
    put_u64(at, w);
    at += 8;
  }
  for (double x : state.q) {
    put_f64(at, x);
    at += 8;
  }
}

bool resume_header_ok(const uint8_t* record, size_t len) {
  return record != nullptr && len >= kResumeHeader &&
         std::memcmp(record, "stlr", 4) == 0 &&
         (uint32_t)(get_u64(record) >> 32) == kResumeVersion;
}

// The transitions-so-far field, or 0 for a record this runtime cannot read
// (sample_multi_metric then names what is wrong with it).
int64_t resume_offset(const uint8_t* record, size_t len) {
  if (!resume_header_ok(record, len)) return 0;
  const uint64_t offset = get_u64(record + 24);
  return offset <= (uint64_t)std::numeric_limits<int>::max() ? (int64_t)offset
                                                             : 0;
}

// Throws std::invalid_argument naming what is wrong with chain c's record.
stanli::ChainState read_resume(const stanli_model& m, int c,
                               const uint8_t* record, size_t len,
                               int64_t* transitions) {
  const std::string chain = "resume record for chain " + std::to_string(c + 1);
  const int64_t n = m.ex->n_params();
  if (record == nullptr) throw std::invalid_argument(chain + " is null");
  if (len < 8 || std::memcmp(record, "stlr", 4) != 0)
    throw std::invalid_argument(chain + " is not a stanli resume record");
  const uint32_t version = (uint32_t)(get_u64(record) >> 32);
  if (version != kResumeVersion)
    throw std::invalid_argument(
        chain + " has format version " + std::to_string(version) +
        "; this runtime reads version " + std::to_string(kResumeVersion));
  if (len < kResumeHeader) throw std::invalid_argument(chain + " is truncated");
  if (get_u64(record + 8) != (uint64_t)n)
    throw std::invalid_argument(
        chain + " has " + std::to_string(get_u64(record + 8)) +
        " unconstrained parameters; this model has " + std::to_string(n));
  if (len != resume_size(n))
    throw std::invalid_argument(chain + " is " + std::to_string(len) +
                                " bytes; this model's records are " +
                                std::to_string(resume_size(n)) + " bytes");
  if (get_u64(record + 16) != m.resume_hash)
    throw std::invalid_argument(
        chain + " comes from a different model or data than this model");
  if (get_u64(record + 24) > (uint64_t)std::numeric_limits<int>::max())
    throw std::invalid_argument(chain + " has an invalid transition count");
  *transitions = (int64_t)get_u64(record + 24);
  stanli::ChainState state;
  state.step_size = get_f64(record + 32);
  const uint8_t* at = record + kResumeHeader;
  state.rng.resize(stanli::rng_state_words());
  for (auto& w : state.rng) {
    w = get_u64(at);
    at += 8;
  }
  state.q.resize((size_t)n);
  for (auto& x : state.q) {
    x = get_f64(at);
    at += 8;
  }
  stanli::WaRng probe(1);
  try {
    stanli::restore_rng_state(probe, state.rng);
  } catch (const std::invalid_argument&) {
    throw std::invalid_argument(chain + " holds an invalid RNG state");
  }
  return state;
}

// RapidJSON's UTF-8 Writer reserves `2 + 6 * length` bytes in a 32-bit
// SizeType, so strings longer than this would wrap before writing.
constexpr size_t kMaxJsonStringLen = (UINT32_MAX - 2u) / 6u;
constexpr size_t kMaxJsonDepth = 256;

void check_json_string_len(size_t len, const char* field) {
  if (len > kMaxJsonStringLen)
    throw std::length_error(std::string("BridgeStan manifest field \"") +
                            field + "\" exceeds JSON string length limit");
}

// Enforce nesting depth and string/key length bounds before calling RapidJSON's
// parser (whose SizeType is 32-bit). Every JSON escape sequence is at least as
// long as its decoded UTF-8 output, so bounding raw literal bytes bounds both
// parsed and serialized lengths.
void check_json_bounds(const std::string& json) {
  size_t depth = 0;
  size_t str_len = 0;
  bool in_string = false;
  bool escape = false;
  for (unsigned char ch : json) {
    if (in_string) {
      if (escape) {
        escape = false;
      } else if (ch == '\\') {
        escape = true;
      } else if (ch == '"') {
        in_string = false;
        continue;
      }
      check_json_string_len(++str_len, "data");
      continue;
    }
    if (ch == '"') {
      in_string = true;
      str_len = 0;
    } else if (ch == '{' || ch == '[') {
      if (++depth > kMaxJsonDepth)
        throw std::invalid_argument(
            "the model's data JSON nesting depth exceeds the maximum "
            "supported depth");
    } else if (ch == '}' || ch == ']') {
      if (depth > 0) --depth;
    }
  }
}

// Standard base64 with `=` padding, matching base64_decode in
// runtime/src/bridgestan_abi.cpp.
std::string base64_encode(const void* data, size_t bytes, const char* field) {
  static constexpr char digits[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  constexpr size_t kMaxRawBytes = (kMaxJsonStringLen / 4) * 3;
  if (bytes > kMaxRawBytes)
    throw std::length_error(std::string("BridgeStan manifest field \"") +
                            field + "\" exceeds JSON string length limit");
  const size_t encoded_len = ((bytes + 2) / 3) * 4;
  check_json_string_len(encoded_len, field);
  const auto* p = static_cast<const unsigned char*>(data);
  std::string out;
  out.reserve(encoded_len);
  for (size_t i = 0; i < bytes; i += 3) {
    const uint32_t a = p[i];
    const uint32_t b = i + 1 < bytes ? p[i + 1] : 0;
    const uint32_t c = i + 2 < bytes ? p[i + 2] : 0;
    const uint32_t word = (a << 16) | (b << 8) | c;
    out.push_back(digits[(word >> 18) & 63]);
    out.push_back(digits[(word >> 12) & 63]);
    out.push_back(i + 1 < bytes ? digits[(word >> 6) & 63] : '=');
    out.push_back(i + 2 < bytes ? digits[word & 63] : '=');
  }
  return out;
}

// The data argument bs_model_construct reads: the object in `data_json` with
// a "__stanli" manifest for this runtime as its first member, replacing any
// manifest already there. When `whiten` is non-null, the manifest also carries
// a "whiten" object matching read_whiten in runtime/src/bridgestan_abi.cpp.
std::string bridgestan_payload(const std::string& data_json,
                               const std::string& mir, const std::string& name,
                               const stanli::WhitenSpec* whiten = nullptr) {
  static_assert(sizeof(double) == 8 && sizeof(int64_t) == 8,
                "whitening manifest expects 8-byte double and int64_t");
  check_json_bounds(data_json);
  check_json_string_len(mir.size(), "mir");
  check_json_string_len(name.size(), "name");
  stanli_rapidjson::Document data = stanli::parse_data_document(data_json);
  if (!data.IsObject())
    throw std::invalid_argument("the model's data is not a JSON object");
  stanli_rapidjson::Document out(stanli_rapidjson::kObjectType);
  auto& a = out.GetAllocator();
  stanli_rapidjson::Value manifest(stanli_rapidjson::kObjectType);
  manifest.AddMember("build_id",
                     stanli_rapidjson::Value(stanli::runtime_build_id(), a), a);
  manifest.AddMember("mir",
                     stanli_rapidjson::Value(
                         mir.data(), (stanli_rapidjson::SizeType)mir.size(), a),
                     a);
  manifest.AddMember(
      "name",
      stanli_rapidjson::Value(name.data(),
                              (stanli_rapidjson::SizeType)name.size(), a),
      a);
  if (whiten != nullptr) {
    auto pack = [&](const auto& vec, const char* field) {
      constexpr size_t elem_size = sizeof(vec[0]);
      static_assert(elem_size == 8,
                    "whitening manifest expects 8-byte elements");
      if (vec.size() > SIZE_MAX / elem_size)
        throw std::length_error(std::string("BridgeStan manifest field \"") +
                                field + "\" exceeds JSON string length limit");
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
      std::vector<uint8_t> le_bytes(vec.size() * elem_size);
      for (size_t i = 0; i < vec.size(); ++i) {
        uint64_t bits = 0;
        std::memcpy(&bits, &vec[i], elem_size);
        put_u64(le_bytes.data() + i * elem_size, bits);
      }
      const std::string b64 =
          base64_encode(le_bytes.data(), le_bytes.size(), field);
#else
      const std::string b64 =
          base64_encode(vec.data(), vec.size() * elem_size, field);
#endif
      return stanli_rapidjson::Value(
          b64.data(), static_cast<stanli_rapidjson::SizeType>(b64.size()), a);
    };
    stanli_rapidjson::Value w(stanli_rapidjson::kObjectType);
    w.AddMember("q_hat", pack(whiten->q_hat, "whiten.q_hat"), a);
    w.AddMember("perm", pack(whiten->perm, "whiten.perm"), a);
    w.AddMember("col_ptr", pack(whiten->col_ptr, "whiten.col_ptr"), a);
    w.AddMember("row_idx", pack(whiten->row_idx, "whiten.row_idx"), a);
    w.AddMember("values", pack(whiten->values, "whiten.values"), a);
    if (whiten->has_c()) {
      w.AddMember("c", pack(whiten->c, "whiten.c"), a);
      if (whiten->k > 0) {
        w.AddMember("k", stanli_rapidjson::Value(whiten->k), a);
        w.AddMember("b", pack(whiten->cb, "whiten.b"), a);
        w.AddMember("w", pack(whiten->cw, "whiten.w"), a);
      }
    }
    manifest.AddMember("whiten", w, a);
  }
  out.AddMember("__stanli", manifest, a);
  // `data` outlives the write below, so its members move rather than copy.
  for (auto& member : data.GetObject())
    if (member.name != "__stanli")
      out.AddMember(member.name.Move(), member.value.Move(), a);
  stanli_rapidjson::StringBuffer buffer;
  stanli_rapidjson::Writer<stanli_rapidjson::StringBuffer,
                           stanli_rapidjson::UTF8<>, stanli_rapidjson::UTF8<>,
                           stanli_rapidjson::CrtAllocator,
                           stanli_rapidjson::kWriteNanAndInfFlag>
      writer(buffer);
  out.Accept(writer);
  return std::string(buffer.GetString(), buffer.GetSize());
}

void copy_out(double* to, const std::vector<double>& from) {
  if (to != nullptr && !from.empty())
    std::memcpy(to, from.data(), sizeof(double) * from.size());
}

}  // namespace

extern "C" {

static stanli_model* model_new(const char* mir_text, const char* data_json,
                               const stanli_model_opts& opts, char* err,
                               size_t err_len) {
  const uint32_t seed = opts.seed;
  const bool threads_auto =
      opts.threads_per_chain == STANLI_THREADS_PER_CHAIN_AUTO;
  const int threads_per_chain = threads_auto ? 1 : opts.threads_per_chain;
  return guarded(
      err, err_len, static_cast<stanli_model*>(nullptr),
      [&]() -> stanli_model* {
        if (mir_text == nullptr)
          throw std::invalid_argument("MIR text is null");
        const char* data_text = data_json == nullptr ? "{}" : data_json;
        if (threads_per_chain < 1)
          throw std::invalid_argument(
              "threads_per_chain must be positive, or "
              "STANLI_THREADS_PER_CHAIN_AUTO (0)");
        if (threads_per_chain > 1 && !stanli::thread_safe_build())
          throw std::invalid_argument(
              "threads_per_chain > 1 requires a thread-safe runtime");
        auto m = std::make_unique<stanli_model>();
        m->threads_per_chain = threads_per_chain;
        m->threads_auto = threads_auto;
        stanli::DataMap data = stanli::DataMap::from_json(data_text);
        stanli::CompileOptions options;
        options.reduce_sum_threads = threads_per_chain;
        options.outline_parfor = threads_auto || threads_per_chain > 1;
        options.parallel_blas = opts.parallel_blas != 0;
        options.execution_report = opts.execution_report != 0;
        switch (opts.parallel_write_array) {
          case STANLI_PARALLEL_WA_AUTO:
            options.parallel_write_array = stanli::ParallelWriteArray::Auto;
            break;
          case STANLI_PARALLEL_WA_OFF:
            options.parallel_write_array = stanli::ParallelWriteArray::Off;
            break;
          case STANLI_PARALLEL_WA_FORCE:
            options.parallel_write_array = stanli::ParallelWriteArray::Force;
            break;
          default:
            throw std::invalid_argument("unknown parallel_write_array");
        }
        m->cm = stanli::compile_model(mir_text, data, seed, options);
        // Draws always carry the whole section, so a model whose write_array
        // could not be lowered is refused here, with the reason.
        if (m->cm.write_array) m->cm.write_array->require();
        if (m->cm.program.jacobian_terms) {
          m->source = std::make_shared<const stanli_model::Source>(
              stanli_model::Source{mir_text, std::move(data), seed, options});
        }
        data = stanli::DataMap();
        // Resume records name the posterior they continue: the program text,
        // the data text, the v1 mode byte (always 0 now that --fast-math is
        // removed, preserved so existing default-mode resume records remain
        // valid), and the construction seed only when transformed data drew
        // from it (otherwise the seed changes nothing).
        Fnv1a hash;
        hash.add_string(mir_text);
        hash.add_string(data_text);
        const unsigned char mode = 0;
        hash.add(&mode, 1);
        if (m->cm.transformed_data_draws) hash.add(&seed, sizeof seed);
        m->resume_hash = hash.h;
        m->reduce_sum_count = (int)m->cm.reduce_sum_chunks.size();
        m->row_chunk_count = (int)m->cm.row_chunks.size();
        m->parfor_count = (int)m->cm.parfor_chunks.size();
        m->reduce_sum_fallbacks.assign(m->cm.reduce_sum_fallbacks.begin(),
                                       m->cm.reduce_sum_fallbacks.end());
        m->has_print = program_has_print(m->cm.program) ||
                       (m->cm.write_array &&
                        program_has_print(m->cm.write_array->program));
        m->ex = std::make_unique<stanli::Executor>(std::move(m->cm.program));
        if (m->wants_team()) {
          m->reduce_team = std::make_unique<stanli::ReduceExecutionContext>(
              threads_per_chain);
          m->ex->set_reduce_context(m->reduce_team.get());
        }
        for (const auto& v : m->cm.views) m->n_con += v.len;
        m->flat_names = stanli::CompiledModel::csv_names(m->cm.views);
        m->con_vars = variables_of(m->cm.views);
        annotate(m->con_vars, m->cm.annotations);
        if (m->cm.write_array) {
          auto& wa = *m->cm.write_array;
          if (!wa.columns.empty()) {
            m->wa_ex =
                std::make_unique<stanli::Executor>(std::move(wa.program));
            m->wa_cols = wa.columns;
            m->wa_names = stanli::CompiledModel::csv_names(wa.columns);
            m->wa_vars = variables_of(wa.columns);
            annotate(m->wa_vars, m->cm.annotations);
            for (const auto& c : wa.columns) m->wa_n += c.len;
            m->wa_gq_start = scalar_column_start(wa.columns, wa.n_gq_start);
          }
        }
        stanli::report_execution_host("capi", m->cm, m->wa_ex != nullptr,
                                      "unavailable_or_empty");
        return m.release();
      });
}

void stanli_run_callbacks_init(stanli_run_callbacks* cb) {
  if (cb == nullptr) return;
  *cb = stanli_run_callbacks{};
  cb->struct_size = sizeof(stanli_run_callbacks);
}

void stanli_model_opts_init(stanli_model_opts* o) {
  if (o == nullptr) return;
  *o = stanli_model_opts{};
  o->struct_size = sizeof(stanli_model_opts);
  o->seed = 1;
  o->threads_per_chain = STANLI_THREADS_PER_CHAIN_AUTO;
  o->execution_report = 0;
  o->parallel_write_array = STANLI_PARALLEL_WA_AUTO;
  o->parallel_blas = 0;
}

stanli_model* stanli_model_new_with_opts(const char* mir_text,
                                         const char* data_json,
                                         const stanli_model_opts* opts,
                                         char* err, size_t err_len) {
  stanli_model_opts o;
  if (!read_sized_opts(opts, &o, stanli_model_opts_init, "stanli_model_opts",
                       err, err_len))
    return nullptr;
  return model_new(mir_text, data_json, o, err, err_len);
}

#ifdef STANLI_EMBED_STANC
}  // extern "C"

// C++ linkage: these return C++ types.
namespace {
char* dup_string(const std::string& text) {
  char* out = static_cast<char*>(std::malloc(text.size() + 1));
  if (out != nullptr) std::memcpy(out, text.c_str(), text.size() + 1);
  return out;
}

std::vector<CompilerMessage> compiler_messages(const stanli::StancResult& r) {
  std::vector<CompilerMessage> out;
  for (const auto& w : r.warnings) out.push_back({STANLI_COMPILER_WARNING, w});
  return out;
}
}  // namespace

extern "C" {
#endif

static stanli_model* model_new_from_stan(const char* stan_code,
                                         const char* filename,
                                         const char* data_json,
                                         const stanli_model_opts& opts,
                                         char* err, size_t err_len) {
  return guarded(
      err, err_len, static_cast<stanli_model*>(nullptr),
      [&]() -> stanli_model* {
#ifdef STANLI_EMBED_STANC
        if (stan_code == nullptr) {
          put_err(err, err_len, "Stan source is null");
          return nullptr;
        }
        const stanli::StancResult compiled = stanli::embedded_stanc_compile(
            stan_code, filename, nullptr, 0, stanli::kStancModelOnly);
        if (!compiled.mir) {
          put_err(err, err_len, compiled.error.c_str());
          return nullptr;
        }
        std::unique_ptr<stanli_model, decltype(&stanli_model_free)> m(
            model_new(compiled.mir->c_str(), data_json, opts, err, err_len),
            stanli_model_free);
        if (m) m->compiler_messages = compiler_messages(compiled);
        return m.release();
#else
        (void)stan_code;
        (void)filename;
        (void)data_json;
        (void)opts;
        put_err(err, err_len, "this build does not embed stanc3");
        return nullptr;
#endif
      });
}

stanli_model* stanli_model_new_from_stan(const char* stan_code,
                                         const char* filename,
                                         const char* data_json,
                                         const stanli_model_opts* opts,
                                         char* err, size_t err_len) {
  stanli_model_opts o;
  if (!read_sized_opts(opts, &o, stanli_model_opts_init, "stanli_model_opts",
                       err, err_len))
    return nullptr;
  return model_new_from_stan(stan_code, filename, data_json, o, err, err_len);
}

static stanli_compilation* compile_stan(const char* stan_code,
                                        const char* filename,
                                        const char* const* include_paths,
                                        size_t include_path_count, int flags) {
  try {
    auto c = std::make_unique<stanli_compilation>();
    if (stan_code == nullptr ||
        (include_path_count && include_paths == nullptr)) {
      c->error = "Stan source or include_paths is null";
      return c.release();
    }
    for (size_t i = 0; i < include_path_count; ++i) {
      if (include_paths[i] == nullptr) {
        c->error = "include_paths contains a null path";
        return c.release();
      }
    }
#ifdef STANLI_EMBED_STANC
    stanli::StancResult compiled = stanli::embedded_stanc_compile(
        stan_code, filename, include_paths, include_path_count, flags);
    c->messages = compiler_messages(compiled);
    c->mir = std::move(compiled.mir);
    c->error = std::move(compiled.error);
#else
    (void)filename;
    (void)flags;
    c->error = "this build does not embed stanc3";
#endif
    return c.release();
  } catch (const std::bad_alloc&) {
    return nullptr;
  } catch (const std::exception& e) {
    try {
      auto c = std::make_unique<stanli_compilation>();
      c->error = e.what();
      return c.release();
    } catch (...) {
      return nullptr;
    }
  } catch (...) {
    return nullptr;
  }
}

const char* stanli_compilation_mir(const stanli_compilation* c) {
  return c != nullptr && c->mir ? c->mir->c_str() : nullptr;
}

const char* stanli_compilation_error(const stanli_compilation* c) {
  return c == nullptr || c->mir ? nullptr : c->error.c_str();
}

int64_t stanli_compilation_n_messages(const stanli_compilation* c) {
  return c == nullptr ? 0 : (int64_t)c->messages.size();
}

stanli_compiler_message_kind stanli_compilation_message_kind(
    const stanli_compilation* c, int64_t i) {
  if (c == nullptr || i < 0 || i >= (int64_t)c->messages.size())
    return STANLI_COMPILER_MESSAGE_NONE;
  return c->messages[(size_t)i].kind;
}

const char* stanli_compilation_message(const stanli_compilation* c, int64_t i) {
  if (c == nullptr || i < 0 || i >= (int64_t)c->messages.size()) return nullptr;
  return c->messages[(size_t)i].text.c_str();
}

stanli_compilation* stanli_compile_stan(const char* stan_code,
                                        const char* filename,
                                        const char* const* include_paths,
                                        size_t include_path_count,
                                        int model_only) {
  return compile_stan(stan_code, filename, include_paths, include_path_count,
                      model_only != 0 ? stanli::kStancModelOnly : 0);
}

void stanli_compilation_free(stanli_compilation* c) { delete c; }

}  // extern "C"

// One type in a data declaration: its kind, its extents (-1 for one that
// depends on data) and, for a tuple, the types of its parts.
struct stanli_data_declarations {
  struct Type {
    stanli_type_kind kind = STANLI_TYPE_NONE;
    std::vector<int64_t> dims;
    int64_t n_array_dims = 0;
    std::vector<int64_t> parts;
  };
  std::vector<std::string> names;
  std::vector<int64_t> roots;
  std::vector<Type> types;
};

namespace {

using Declarations = stanli_data_declarations;

stanli_type_kind type_kind(const std::string& base) {
  if (base == "SInt") return STANLI_TYPE_INT;
  if (base == "SReal") return STANLI_TYPE_REAL;
  if (base == "SComplex") return STANLI_TYPE_COMPLEX;
  if (base == "SVector") return STANLI_TYPE_VECTOR;
  if (base == "SRowVector") return STANLI_TYPE_ROW_VECTOR;
  if (base == "SMatrix") return STANLI_TYPE_MATRIX;
  if (base == "SComplexVector") return STANLI_TYPE_COMPLEX_VECTOR;
  if (base == "SComplexRowVector") return STANLI_TYPE_COMPLEX_ROW_VECTOR;
  if (base == "SComplexMatrix") return STANLI_TYPE_COMPLEX_MATRIX;
  throw std::invalid_argument("data declaration of unknown type " + base);
}

int64_t own_rank(stanli_type_kind kind) {
  switch (kind) {
    case STANLI_TYPE_VECTOR:
    case STANLI_TYPE_ROW_VECTOR:
    case STANLI_TYPE_COMPLEX_VECTOR:
    case STANLI_TYPE_COMPLEX_ROW_VECTOR:
      return 1;
    case STANLI_TYPE_MATRIX:
    case STANLI_TYPE_COMPLEX_MATRIX:
      return 2;
    default:
      return 0;
  }
}

std::vector<int64_t> known_dims(const std::vector<stanli::mir::Expr>& dims,
                                size_t begin, size_t end) {
  std::vector<int64_t> out;
  for (size_t k = begin; k < end && k < dims.size(); ++k)
    out.push_back(dims[k].kind == stanli::mir::Expr::LitInt ? dims[k].lit_i
                                                            : -1);
  return out;
}

// The extents of a complex vector or matrix. The MIR keeps them only in the
// declaration's own text, such as `(SComplexVector ((pattern (Lit Int 2))
// (meta ...)))`, one `((pattern ...) ...)` group per extent after the type
// name. An extent that is not a literal, or text that does not have this
// form, gives -1.
std::vector<int64_t> complex_extents(const std::string& raw, int64_t rank) {
  std::vector<int64_t> out;
  const size_t head = raw.find("(SComplex");
  if (head != std::string::npos) {
    int depth = 0;
    for (size_t k = head; k < raw.size(); ++k) {
      if (raw[k] == '(') {
        ++depth;
        if (depth == 2) {
          const std::string literal = "((pattern (Lit Int ";
          if (raw.compare(k, literal.size(), literal) == 0) {
            const size_t start = k + literal.size();
            size_t end = start;
            while (end < raw.size() && std::isdigit((unsigned char)raw[end]))
              ++end;
            out.push_back(end > start && end < raw.size() && raw[end] == ')'
                              ? std::stoll(raw.substr(start, end - start))
                              : -1);
          } else {
            out.push_back(-1);
          }
        }
      } else if (raw[k] == ')' && --depth == 0) {
        break;
      }
    }
  }
  if ((int64_t)out.size() != rank) out.assign((size_t)rank, -1);
  return out;
}

int64_t add_leaf_type(Declarations& d, const stanli::mir::SizedType& type,
                      size_t begin) {
  Declarations::Type t;
  t.kind = type_kind(type.base == "SArray" ? type.elem_base : type.base);
  t.dims = known_dims(type.dims, begin, type.dims.size());
  // The MIR's dims of a complex container are those of the arrays around it.
  if (t.kind == STANLI_TYPE_COMPLEX_VECTOR ||
      t.kind == STANLI_TYPE_COMPLEX_ROW_VECTOR ||
      t.kind == STANLI_TYPE_COMPLEX_MATRIX) {
    const std::vector<int64_t> own =
        complex_extents(type.raw, own_rank(t.kind));
    t.dims.insert(t.dims.end(), own.begin(), own.end());
  }
  t.n_array_dims = (int64_t)t.dims.size() - own_rank(t.kind);
  d.types.push_back(std::move(t));
  return (int64_t)d.types.size() - 1;
}

// The tuple at `depth` of the leaves' paths. Each leaf's type has the
// extents of every enclosing array of tuples, then its own; its path says
// where each array of tuples ends.
int64_t add_tuple_type(
    Declarations& d,
    const std::vector<const stanli::mir::detail::TupleLeaf*>& leaves,
    size_t depth) {
  const auto* first = leaves.front();
  const size_t begin = depth == 0 ? 0 : first->path[depth - 1].before;
  Declarations::Type t;
  t.kind = STANLI_TYPE_TUPLE;
  t.dims = known_dims(first->type.dims, begin, first->path[depth].before);
  t.n_array_dims = (int64_t)t.dims.size();
  std::vector<int64_t> parts;
  for (size_t k = 0; k < leaves.size();) {
    const int component = leaves[k]->path[depth].component;
    std::vector<const stanli::mir::detail::TupleLeaf*> group;
    for (; k < leaves.size() && leaves[k]->path[depth].component == component;
         ++k)
      group.push_back(leaves[k]);
    if (group.size() == 1 && group[0]->path.size() == depth + 1)
      parts.push_back(
          add_leaf_type(d, group[0]->type, group[0]->path[depth].before));
    else
      parts.push_back(add_tuple_type(d, group, depth + 1));
  }
  t.parts = std::move(parts);
  d.types.push_back(std::move(t));
  return (int64_t)d.types.size() - 1;
}

const Declarations::Type* declared_type(const Declarations* d, int64_t type) {
  if (d == nullptr || type < 0 || type >= (int64_t)d->types.size())
    return nullptr;
  return &d->types[(size_t)type];
}

// The declarations of the data block, or of the parameters block. A tuple
// variable appears in the program as its leaves, which are put back together.
stanli_data_declarations* declarations_new(const char* mir, bool parameters,
                                           char* err, size_t err_len) {
  return guarded(
      err, err_len, static_cast<stanli_data_declarations*>(nullptr),
      [&]() -> stanli_data_declarations* {
        if (mir == nullptr) throw std::invalid_argument("mir is null");
        const stanli::mir::Program p = stanli::decode_program(mir);
        std::vector<std::pair<std::string, const stanli::mir::SizedType*>> vars;
        if (parameters) {
          for (const stanli::mir::OutputVar& out : p.output_vars)
            if (out.block == stanli::mir::OutputVar::Block::Parameters)
              vars.emplace_back(out.name, &out.type);
        } else {
          for (const auto& [name, type] : p.input_vars)
            vars.emplace_back(name, &type);
        }
        auto d = std::make_unique<Declarations>();
        std::set<std::string> done;
        for (const auto& [name, type] : vars) {
          const stanli::mir::detail::TupleLeaf* leaf =
              p.tuples ? p.tuples->leaf(name) : nullptr;
          // An output tuple keeps its own name; its leaves say its type.
          if (leaf == nullptr && p.tuples && p.tuples->leaves_of.count(name)) {
            const std::vector<std::string>& of = p.tuples->leaves_of.at(name);
            if (!of.empty()) leaf = p.tuples->leaf(of.front());
          }
          if (leaf == nullptr) {
            d->names.push_back(name);
            d->roots.push_back(add_leaf_type(*d, *type, 0));
            continue;
          }
          if (!done.insert(leaf->base).second) continue;
          std::vector<const stanli::mir::detail::TupleLeaf*> leaves;
          for (const std::string& v : p.tuples->leaves_of.at(leaf->base))
            leaves.push_back(p.tuples->leaf(v));
          d->names.push_back(leaf->base);
          d->roots.push_back(add_tuple_type(*d, leaves, 0));
        }
        return d.release();
      });
}

}  // namespace

extern "C" {

stanli_data_declarations* stanli_data_declarations_new(const char* mir,
                                                       char* err,
                                                       size_t err_len) {
  return declarations_new(mir, false, err, err_len);
}

stanli_data_declarations* stanli_parameter_declarations_new(const char* mir,
                                                            char* err,
                                                            size_t err_len) {
  return declarations_new(mir, true, err, err_len);
}

void stanli_data_declarations_free(stanli_data_declarations* d) { delete d; }

int64_t stanli_data_declarations_n(const stanli_data_declarations* d) {
  return d == nullptr ? 0 : (int64_t)d->names.size();
}

const char* stanli_data_declaration_name(const stanli_data_declarations* d,
                                         int64_t i) {
  if (d == nullptr || i < 0 || i >= (int64_t)d->names.size()) return nullptr;
  return d->names[(size_t)i].c_str();
}

int64_t stanli_data_declaration_type(const stanli_data_declarations* d,
                                     int64_t i) {
  if (d == nullptr || i < 0 || i >= (int64_t)d->roots.size()) return -1;
  return d->roots[(size_t)i];
}

stanli_type_kind stanli_type_kind_of(const stanli_data_declarations* d,
                                     int64_t type) {
  const auto* t = declared_type(d, type);
  return t == nullptr ? STANLI_TYPE_NONE : t->kind;
}

int64_t stanli_type_n_array_dims(const stanli_data_declarations* d,
                                 int64_t type) {
  const auto* t = declared_type(d, type);
  return t == nullptr ? -1 : t->n_array_dims;
}

int64_t stanli_type_n_dims(const stanli_data_declarations* d, int64_t type) {
  const auto* t = declared_type(d, type);
  return t == nullptr ? -1 : (int64_t)t->dims.size();
}

int64_t stanli_type_dim(const stanli_data_declarations* d, int64_t type,
                        int64_t k) {
  const auto* t = declared_type(d, type);
  if (t == nullptr || k < 0 || k >= (int64_t)t->dims.size()) return -1;
  return t->dims[(size_t)k];
}

int64_t stanli_type_n_parts(const stanli_data_declarations* d, int64_t type) {
  const auto* t = declared_type(d, type);
  return t == nullptr ? 0 : (int64_t)t->parts.size();
}

int64_t stanli_type_part(const stanli_data_declarations* d, int64_t type,
                         int64_t k) {
  const auto* t = declared_type(d, type);
  if (t == nullptr || k < 0 || k >= (int64_t)t->parts.size()) return -1;
  return t->parts[(size_t)k];
}

void stanli_string_free(char* p) { std::free(p); }

void stanli_capture_messages(int enable) {
  stanli::set_message_capture(enable != 0);
}

namespace {

char* copy_message_string(const std::string& text) {
  if (text.empty()) return nullptr;
  char* out = static_cast<char*>(std::malloc(text.size() + 1));
  if (out == nullptr) return nullptr;
  std::memcpy(out, text.c_str(), text.size() + 1);
  return out;
}

}  // namespace

char* stanli_take_messages(void) {
  return guarded(nullptr, 0, static_cast<char*>(nullptr), [] {
    return copy_message_string(stanli::take_captured_messages());
  });
}

stanli_message_queue* stanli_message_queue_new(void) {
  return new (std::nothrow) stanli_message_queue();
}

void stanli_message_queue_free(stanli_message_queue* q) {
  stanli::detach_thread_message_queue(q);
  delete q;
}

char* stanli_message_queue_take(stanli_message_queue* q) {
  if (q == nullptr) return nullptr;
  return guarded(nullptr, 0, static_cast<char*>(nullptr),
                 [q] { return copy_message_string(q->take()); });
}

stanli_message_queue* stanli_set_thread_message_queue(stanli_message_queue* q) {
  return stanli::set_thread_message_queue(q);
}

const char* stanli_build_id(void) { return stanli::runtime_build_id(); }

char* stanli_model_bridgestan_data(const stanli_model* m, const char* data_json,
                                   const char* mir, const char* name, char* err,
                                   size_t err_len) {
  if (mir == nullptr) {
    put_err(err, err_len, "MIR text is null");
    return nullptr;
  }
  return guarded(err, err_len, static_cast<char*>(nullptr), [&]() -> char* {
    const std::string text = bridgestan_payload(
        data_json == nullptr ? "{}" : data_json, mir,
        name == nullptr || name[0] == '\0' ? "stanli_model" : name,
        m != nullptr ? m->whiten.get() : nullptr);
    char* out = static_cast<char*>(std::malloc(text.size() + 1));
    if (out == nullptr) {
      put_err(err, err_len, "out of memory");
      return nullptr;
    }
    std::memcpy(out, text.c_str(), text.size() + 1);
    return out;
  });
}

int stanli_model_has_print(const stanli_model* m) {
  return m != nullptr && m->has_print ? 1 : 0;
}

int stanli_abi_version(void) { return STANLI_ABI_VERSION; }

int stanli_has_embedded_stanc(void) {
#ifdef STANLI_EMBED_STANC
  return 1;
#else
  return 0;
#endif
}

void stanli_model_free(stanli_model* m) { delete m; }

int64_t stanli_n_unconstrained(const stanli_model* m) {
  return m == nullptr ? 0 : m->ex->n_params();
}

int stanli_unconstrain_inits(stanli_model* m, const char* inits_json,
                             const double* fallback_q, size_t fallback_len,
                             double* out_q, size_t out_len, char* err,
                             size_t err_len) {
  return guarded(err, err_len, 1, [&] {
    if (m == nullptr || inits_json == nullptr)
      throw std::invalid_argument("null argument to stanli_unconstrain_inits");
    const size_t n = (size_t)m->ex->n_params();
    if (out_len != n)
      throw std::invalid_argument(
          "out_q length " + std::to_string(out_len) +
          " does not match unconstrained parameter count " + std::to_string(n));
    if (n > 0 && out_q == nullptr)
      throw std::invalid_argument("null argument to stanli_unconstrain_inits");
    if (fallback_q == nullptr) {
      if (m->whiten) {
        std::vector<double> inner((size_t)m->whiten->n);
        stanli::unconstrain_inits_json(m->cm, inits_json, inner.data());
        m->whiten->to_z(inner.data(), out_q);
      } else {
        stanli::unconstrain_inits_json(m->cm, inits_json, out_q);
      }
      return 0;
    }
    if (fallback_len != n)
      throw std::invalid_argument(
          "fallback_q length " + std::to_string(fallback_len) +
          " does not match unconstrained parameter count " + std::to_string(n));
    if (m->whiten) {
      const stanli::DataMap supplied = stanli::DataMap::from_json(inits_json);
      std::vector<double> inner_fallback((size_t)m->whiten->n);
      std::vector<double> inner_out((size_t)m->whiten->n);
      if (m->whiten->n > 0) m->whiten->to_q(fallback_q, inner_fallback.data());
      stanli::unconstrain_inits_partial(
          m->cm,
          std::map<std::string, stanli::DataMap::Entry>(
              supplied.entries().begin(), supplied.entries().end()),
          inner_fallback.data(), inner_fallback.size(), inner_out.data(),
          inner_out.size());
      if (supplied.entries().empty()) {
        if (n > 0) std::copy_n(fallback_q, n, out_q);
      } else if (m->whiten->n > 0) {
        m->whiten->to_z(inner_out.data(), out_q);
      }
    } else {
      stanli::unconstrain_inits_partial_json(m->cm, inits_json, fallback_q,
                                             fallback_len, out_q, out_len);
    }
    return 0;
  });
}

stanli_model* stanli_model_whiten(const stanli_model* inner,
                                  const double* q_hat, int64_t n,
                                  const int64_t* perm, const int64_t* col_ptr,
                                  const int64_t* row_idx, const double* values,
                                  int64_t nnz, int64_t k, const double* c,
                                  const double* b, const double* w, char* err,
                                  size_t err_len) {
  return guarded(
      err, err_len, static_cast<stanli_model*>(nullptr),
      [&]() -> stanli_model* {
        if (inner == nullptr) throw std::invalid_argument("null model");
        if (inner->whiten)
          throw std::invalid_argument("the model is already whitened");
        if (n != inner->ex->n_params())
          throw std::invalid_argument("q_hat has " + std::to_string(n) +
                                      " elements, the model has " +
                                      std::to_string(inner->ex->n_params()) +
                                      " unconstrained parameters");
        const auto spec = stanli::make_whiten_spec(
            q_hat, n, perm, col_ptr, row_idx, values, nnz, k, c, b, w);
        auto m = std::make_unique<stanli_model>();
        m->cm = inner->cm;
        m->threads_per_chain = inner->threads_per_chain;
        m->threads_auto = inner->threads_auto;
        m->reduce_sum_count = inner->reduce_sum_count;
        m->row_chunk_count = inner->row_chunk_count;
        m->parfor_count = inner->parfor_count;
        m->reduce_sum_fallbacks = inner->reduce_sum_fallbacks;
        m->has_print = inner->has_print;
        m->flat_names = inner->flat_names;
        m->n_con = inner->n_con;
        m->wa_cols = inner->wa_cols;
        m->wa_names = inner->wa_names;
        m->wa_n = inner->wa_n;
        m->wa_gq_start = inner->wa_gq_start;
        m->compiler_messages = inner->compiler_messages;
        m->con_vars = inner->con_vars;
        m->wa_vars = inner->wa_vars;
        m->whiten = spec;
        m->ex = std::make_unique<stanli::Executor>(
            stanli::whiten_program(inner->ex->model(), spec));
        {
          // The inner model drops its source once it has compiled (or failed
          // to compile) the program without the Jacobian, so take whichever
          // of the three it holds.
          std::lock_guard<std::mutex> lock(inner->no_jacobian_mu);
          m->source = inner->source;
          m->no_jacobian_error = inner->no_jacobian_error;
          if (inner->ex_no_jacobian)
            m->ex_no_jacobian = std::make_unique<stanli::Executor>(
                stanli::whiten_program(inner->ex_no_jacobian->model(), spec));
        }
        if (m->wants_team()) {
          m->reduce_team = std::make_unique<stanli::ReduceExecutionContext>(
              m->threads_per_chain);
          m->ex->set_reduce_context(m->reduce_team.get());
          if (m->ex_no_jacobian)
            m->ex_no_jacobian->set_reduce_context(m->reduce_team.get());
        }
        if (inner->wa_ex)
          m->wa_ex = std::make_unique<stanli::Executor>(
              stanli::whiten_program(inner->wa_ex->model(), spec));
        Fnv1a hash;
        hash.add(&inner->resume_hash, sizeof inner->resume_hash);
        hash.add(spec->q_hat.data(), sizeof(double) * spec->q_hat.size());
        hash.add(spec->perm.data(), sizeof(int64_t) * spec->perm.size());
        hash.add(spec->col_ptr.data(), sizeof(int64_t) * spec->col_ptr.size());
        hash.add(spec->row_idx.data(), sizeof(int64_t) * spec->row_idx.size());
        hash.add(spec->values.data(), sizeof(double) * spec->values.size());
        hash.add(&spec->k, sizeof spec->k);
        hash.add(spec->c.data(), sizeof(double) * spec->c.size());
        hash.add(spec->cb.data(), sizeof(double) * spec->cb.size());
        hash.add(spec->cw.data(), sizeof(double) * spec->cw.size());
        m->resume_hash = hash.h;
        return m.release();
      });
}

struct stanli_sparse_factor {
  stanli::SparseFactor f;
};

stanli_sparse_factor* stanli_sparse_factor_new(
    int64_t n, const int64_t* col_ptr, const int64_t* row_idx,
    const double* values, const int64_t* perm, char* err, size_t err_len) {
  return guarded(
      err, err_len, static_cast<stanli_sparse_factor*>(nullptr), [&] {
        auto out = std::make_unique<stanli_sparse_factor>();
        out->f = stanli::sparse_ldlt(n, col_ptr, row_idx, values, perm);
        return out.release();
      });
}

int64_t stanli_sparse_factor_nnz(const stanli_sparse_factor* f) {
  return f == nullptr ? 0 : (int64_t)f->f.row_idx.size();
}

void stanli_sparse_factor_stats(const stanli_sparse_factor* f,
                                int64_t* n_negative, double* log_abs_det) {
  if (f == nullptr) return;
  if (n_negative != nullptr) *n_negative = f->f.n_negative;
  if (log_abs_det != nullptr) *log_abs_det = f->f.log_abs_det;
}

void stanli_sparse_factor_get(const stanli_sparse_factor* f, int64_t* perm,
                              int64_t* col_ptr, int64_t* row_idx,
                              double* values, double* d) {
  if (f == nullptr) return;
  const auto& x = f->f;
  if (perm != nullptr) std::copy(x.perm.begin(), x.perm.end(), perm);
  if (col_ptr != nullptr)
    std::copy(x.col_ptr.begin(), x.col_ptr.end(), col_ptr);
  if (row_idx != nullptr)
    std::copy(x.row_idx.begin(), x.row_idx.end(), row_idx);
  if (values != nullptr) std::copy(x.values.begin(), x.values.end(), values);
  if (d != nullptr) std::copy(x.d.begin(), x.d.end(), d);
}

int stanli_sparse_factor_lowrank(const stanli_sparse_factor* f, int64_t k,
                                 const double* u, double* c, double* b,
                                 double* w, char* err, size_t err_len) {
  if (f == nullptr || u == nullptr || c == nullptr || b == nullptr ||
      w == nullptr) {
    put_err(err, err_len, "null sparse factor or buffer");
    return 1;
  }
  return guarded(err, err_len, 1, [&] {
    const auto r = stanli::sparse_lowrank(f->f, k, u);
    std::copy(r.c.begin(), r.c.end(), c);
    std::copy(r.b.begin(), r.b.end(), b);
    std::copy(r.w.begin(), r.w.end(), w);
    return 0;
  });
}

void stanli_sparse_factor_free(stanli_sparse_factor* f) { delete f; }

struct stanli_whitening {
  stanli::laplace::Result r;
  int64_t n_latent = 0;
};

void stanli_laplace_whiten_opts_init(stanli_laplace_whiten_opts* o) {
  if (o == nullptr) return;
  *o = stanli_laplace_whiten_opts{};
  o->struct_size = sizeof(stanli_laplace_whiten_opts);
  const stanli::laplace::Options d;
  o->seed = d.seed;
  o->max_outer = d.max_outer;
  o->inner_iter = d.inner_iter;
  o->pattern_tolerance = d.pattern_tolerance;
  o->threshold = d.threshold;
  o->repair = STANLI_WHITEN_REPAIR_ABS;
  o->clip = d.clip;
  o->dense_pattern = 0;
  o->dense_hessian = 0;
  o->keep_precision = 0;
}

int stanli_resolve_latent_indices(const stanli_model* m, int64_t n_names,
                                  const char* const* names, int64_t* out_idx,
                                  int64_t* out_len, char* err, size_t err_len) {
  if (out_len != nullptr) *out_len = 0;
  return guarded(err, err_len, 1, [&] {
    if (m == nullptr) throw std::invalid_argument("null model");
    if (n_names < 0) throw std::invalid_argument("n_names must be >= 0");
    if (n_names > 0 && names == nullptr)
      throw std::invalid_argument("names must not be null when n_names > 0");
    if (m->whiten)
      throw std::invalid_argument(
          "this model is already whitened; build the whitened model from the "
          "original one");

    std::vector<std::string> requested;
    if (n_names == 0) {
      for (const Variable& v : m->con_vars) {
        if (std::find(v.annotations.begin(), v.annotations.end(), "latent") !=
            v.annotations.end()) {
          requested.push_back(v.name);
        }
      }
      if (requested.empty())
        throw std::invalid_argument(
            "no parameter is annotated @latent; pass latent=... or declare the "
            "random effects with @latent, for example '@latent vector[J] a;'");
    } else {
      requested.reserve((size_t)n_names);
      for (int64_t i = 0; i < n_names; ++i) {
        if (names[i] == nullptr || names[i][0] == '\0')
          throw std::invalid_argument(
              "latent names must be non-empty parameter names");
        requested.emplace_back(names[i]);
      }
    }

    std::set<std::string> seen;
    for (const std::string& name : requested) {
      if (!seen.insert(name).second)
        throw std::invalid_argument("latent names '" + name + "' twice");
    }

    std::map<std::string, std::pair<int64_t, int64_t>> blocks;
    std::string param_list;
    int64_t offset = 0;
    for (size_t i = 0; i < m->cm.unc_params.size(); ++i) {
      const auto& b = m->cm.unc_params[i];
      blocks[b.name] = {offset, b.len};
      offset += b.len;
      if (!param_list.empty()) param_list += ", ";
      param_list += "'" + b.name + "'";
    }

    const std::vector<Variable>& out_vars =
        m->wa_n > 0 ? m->wa_vars : m->con_vars;
    std::set<std::string> output_bases;
    for (const Variable& v : out_vars) {
      const size_t cut = v.name.find_first_of("[.:");
      output_bases.insert(cut == std::string::npos ? v.name
                                                   : v.name.substr(0, cut));
    }

    std::vector<int64_t> idx;
    for (const std::string& name : requested) {
      auto it = blocks.find(name);
      if (it == blocks.end()) {
        const bool is_output = output_bases.count(name) > 0;
        const char* what =
            is_output
                ? "is a transformed parameter or generated quantity, not a "
                  "parameter"
                : "is not a parameter of this model (data and undeclared names "
                  "are not parameters)";
        throw std::invalid_argument("latent '" + name + "' " + what +
                                    "; the parameters are " + param_list);
      }
      const int64_t start = it->second.first;
      const int64_t len = it->second.second;
      for (int64_t k = 0; k < len; ++k) idx.push_back(start + k);
    }
    std::sort(idx.begin(), idx.end());
    if (out_len != nullptr) *out_len = (int64_t)idx.size();
    if (out_idx != nullptr && !idx.empty())
      std::copy(idx.begin(), idx.end(), out_idx);
    return 0;
  });
}

stanli_whitening* stanli_laplace_whiten(stanli_model* m, const double* q_start,
                                        int64_t n_latent, const int64_t* latent,
                                        const stanli_laplace_whiten_opts* opts,
                                        const stanli_run_callbacks* callbacks,
                                        char* err, size_t err_len) {
  stanli_run_callbacks cb;
  if (!read_callbacks(callbacks, &cb, err, err_len)) return nullptr;
  return guarded_interruptible(
      err, err_len, static_cast<stanli_whitening*>(nullptr), cb.interrupted,
      [&]() -> stanli_whitening* {
        if (m == nullptr || q_start == nullptr || latent == nullptr)
          throw std::invalid_argument(
              "stanli_laplace_whiten needs a model, a starting point and a "
              "latent "
              "index");
        stanli_laplace_whiten_opts o;
        if (!read_sized_opts(opts, &o, stanli_laplace_whiten_opts_init,
                             "stanli_laplace_whiten_opts", err, err_len))
          return nullptr;
        Rules rules;
        rules.at_least("max_outer", o.max_outer, 0);
        rules.at_least("inner_iter", o.inner_iter, 1);
        rules.require(o.repair >= STANLI_WHITEN_REPAIR_ABS &&
                          o.repair <= STANLI_WHITEN_REPAIR_CLIP,
                      "repair must be a stanli_whiten_repair");
        if (o.clip < 0)
          o.clip = o.repair == STANLI_WHITEN_REPAIR_CLIP ? 1e-3 : 1e-8;
        rules.require(
            o.pattern_tolerance >= 0 && o.threshold >= 0 && o.clip >= 0,
            "pattern_tolerance, threshold and clip must be >= 0");
        rules.require(n_latent >= 1,
                      "the latent index needs at least one entry");
        if (!rules.ok()) throw std::invalid_argument(rules.problem());
        const int64_t n = m->ex->n_params();
        std::vector<int> iu;
        for (int64_t k = 0; k < n_latent; ++k) {
          if (latent[k] < 0 || latent[k] >= n)
            throw std::invalid_argument("latent index " +
                                        std::to_string(latent[k]) +
                                        " is outside the unconstrained vector");
          iu.push_back((int)latent[k]);
        }
        stanli::laplace::Options lo;
        lo.seed = o.seed;
        lo.max_outer = o.max_outer;
        lo.inner_iter = o.inner_iter;
        lo.pattern_tolerance = o.pattern_tolerance;
        lo.threshold = o.threshold;
        lo.repair = o.repair == STANLI_WHITEN_REPAIR_ABS
                        ? stanli::laplace::Repair::abs
                    : o.repair == STANLI_WHITEN_REPAIR_ABS_DENSE
                        ? stanli::laplace::Repair::abs_dense
                        : stanli::laplace::Repair::clip;
        lo.clip = o.clip;
        lo.dense_pattern = o.dense_pattern != 0;
        lo.dense_hessian = o.dense_hessian != 0;
        lo.keep_precision = o.keep_precision != 0;

        std::function<bool()> ask;
        if (cb.poll != nullptr) {
          stanli_sample_poll_cb poll = cb.poll;
          void* poll_user = cb.poll_user;
          ask = [poll, poll_user] { return poll(poll_user) != 0; };
        }
        stanli::detail::ThrottledPoll throttle(&ask);
        throttle.check();
        stanli::laplace::Gradient grad(
            [&](const Eigen::VectorXd& q, Eigen::VectorXd& g) {
              throttle.check();
              g.resize(n);
              double lp;
              char why[1024] = "";
              if (stanli_grad(m, q.data(), 1, &lp, g.data(), why, sizeof why) !=
                  STANLI_EVAL_OK)
                throw stanli::laplace::EvalError(why);
              return lp;
            });
        const auto hessian = [&](const Eigen::VectorXd& q) {
          Eigen::MatrixXd h(n, n);
          double lp;
          int stopped = 0;
          char why[4096] = "";
          stanli_run_callbacks hcb;
          stanli_run_callbacks_init(&hcb);
          hcb.poll = cb.poll;
          hcb.poll_user = cb.poll_user;
          hcb.interrupted = &stopped;
          if (stanli_hessian(m, q.data(), &lp, nullptr, h.data(), &hcb, why,
                             sizeof why) != 0)
            throw std::runtime_error(
                std::string("Hessian evaluation failed: ") + why);
          if (stopped) throw stanli::detail::Interrupted{};
          return h;
        };
        auto out = std::make_unique<stanli_whitening>();
        out->r = stanli::laplace::whiten(
            grad, hessian, Eigen::Map<const Eigen::VectorXd>(q_start, n), iu,
            lo);
        out->n_latent = n_latent;
        return out.release();
      });
}

void stanli_whitening_report_init(stanli_whitening_report* r) {
  if (r == nullptr) return;
  *r = stanli_whitening_report{};
  r->struct_size = sizeof(stanli_whitening_report);
}

void stanli_whitening_get_report(const stanli_whitening* r,
                                 stanli_whitening_report* out) {
  if (out == nullptr || out->struct_size < sizeof(size_t)) return;
  const size_t cap =
      std::min(out->struct_size, sizeof(stanli_whitening_report));
  stanli_whitening_report tmp{};
  tmp.struct_size = cap;
  if (r != nullptr) {
    const auto& x = r->r;
    tmp.n = x.n;
    tmp.n_latent = r->n_latent;
    tmp.n_theta = x.n - r->n_latent;
    tmp.nnz = (int64_t)x.values.size();
    tmp.rank = x.rank;
    tmp.n_clipped = x.n_clipped;
    tmp.has_spectrum = x.has_spectrum;
    tmp.min_eigenvalue = x.min_eigenvalue;
    tmp.max_eigenvalue = x.max_eigenvalue;
    tmp.n_colors = x.n_colours;
    tmp.pattern_gradients = x.pattern_gradients;
    tmp.marginal_gradients = x.marginal_gradients;
    tmp.final_gradients = x.final_gradients;
    tmp.outer_iterations = x.outer_iterations;
    tmp.outer_evaluations = x.outer_evaluations;
    tmp.pattern_fallback = x.pattern_fallback;
    tmp.has_precision = x.precision.size() > 0;
  }
  std::memcpy(out, &tmp, cap);
}

void stanli_whitening_get_spec(const stanli_whitening* r, double* q_hat,
                               int64_t* perm, int64_t* col_ptr,
                               int64_t* row_idx, double* values, double* c,
                               double* b, double* w) {
  if (r == nullptr) return;
  const auto& x = r->r;
  if (q_hat != nullptr) std::copy(x.q_hat.data(), x.q_hat.data() + x.n, q_hat);
  if (perm != nullptr) std::copy(x.perm.begin(), x.perm.end(), perm);
  if (col_ptr != nullptr)
    std::copy(x.col_ptr.begin(), x.col_ptr.end(), col_ptr);
  if (row_idx != nullptr)
    std::copy(x.row_idx.begin(), x.row_idx.end(), row_idx);
  if (values != nullptr) std::copy(x.values.begin(), x.values.end(), values);
  if (x.rank == 0) return;
  if (c != nullptr) std::copy(x.c.begin(), x.c.end(), c);
  if (b != nullptr) std::copy(x.b.begin(), x.b.end(), b);
  if (w != nullptr) std::copy(x.w.begin(), x.w.end(), w);
}

void stanli_whitening_get_theta(const stanli_whitening* r, double* theta_start,
                                double* theta_hat) {
  if (r == nullptr) return;
  const auto& x = r->r;
  if (theta_start != nullptr)
    std::copy(x.theta_start.data(), x.theta_start.data() + x.theta_start.size(),
              theta_start);
  if (theta_hat != nullptr)
    std::copy(x.theta_hat.data(), x.theta_hat.data() + x.theta_hat.size(),
              theta_hat);
}

const char* stanli_whitening_outer_message(const stanli_whitening* r) {
  return r == nullptr ? nullptr : r->r.outer_message.c_str();
}

int64_t stanli_whitening_n_warnings(const stanli_whitening* r) {
  return r == nullptr ? 0 : (int64_t)r->r.warnings.size();
}

const char* stanli_whitening_warning(const stanli_whitening* r, int64_t i) {
  if (r == nullptr || i < 0 || i >= (int64_t)r->r.warnings.size())
    return nullptr;
  return r->r.warnings[(size_t)i].c_str();
}

int stanli_whitening_get_precision(const stanli_whitening* r, double* out) {
  if (r == nullptr) return 1;
  const auto& p = r->r.precision;
  if (p.size() == 0 || out == nullptr) return 1;
  std::copy(p.data(), p.data() + p.size(), out);
  return 0;
}

void stanli_whitening_free(stanli_whitening* r) { delete r; }

int stanli_grad(stanli_model* m, const double* q, int jacobian, double* lp,
                double* grad, char* err, size_t err_len) {
  if (m == nullptr || lp == nullptr) {
    put_err(err, err_len, "null argument to stanli_grad");
    if (lp != nullptr) *lp = -std::numeric_limits<double>::infinity();
    return STANLI_EVAL_FAILED;
  }
  const int64_t n = m->ex->n_params();
  if (n > 0 && q == nullptr) {
    put_err(err, err_len, "null parameter vector in stanli_grad");
    *lp = -std::numeric_limits<double>::infinity();
    return STANLI_EVAL_FAILED;
  }
  int status = STANLI_EVAL_OK;
  try {
    stanli::Executor& ex = m->executor(jacobian != 0);
    copy_doubles(ex.params_data(), q, n);
    *lp = grad == nullptr ? ex.forward() : ex.gradient(grad);
    return STANLI_EVAL_OK;
  } catch (const std::domain_error& e) {
    status = STANLI_EVAL_REJECTED;
    put_err(err, err_len, e.what());
  } catch (const std::exception& e) {
    status = stanli::is_internal_error(e) ? STANLI_EVAL_INTERNAL_ERROR
                                          : STANLI_EVAL_FAILED;
    put_err(err, err_len, e.what());
  } catch (...) {
    status = STANLI_EVAL_INTERNAL_ERROR;
    put_err(err, err_len, "unknown error in stanli_grad");
  }
  *lp = -std::numeric_limits<double>::infinity();
  return status;
}

namespace {

// One point of stanli_log_prob_batch: stanli_grad without a gradient, on
// an executor the caller owns for the call. The first failure's message
// goes to *why when why is not null.
int batch_point(stanli::Executor& ex, const double* q, int64_t n, double* lp,
                std::string* why) {
  copy_doubles(ex.params_data(), q, n);
  int status = STANLI_EVAL_OK;
  try {
    *lp = ex.forward();
    return STANLI_EVAL_OK;
  } catch (const std::domain_error& e) {
    status = STANLI_EVAL_REJECTED;
    if (why) *why = e.what();
  } catch (const std::exception& e) {
    status = stanli::is_internal_error(e) ? STANLI_EVAL_INTERNAL_ERROR
                                          : STANLI_EVAL_FAILED;
    if (why) *why = e.what();
  } catch (...) {
    status = STANLI_EVAL_INTERNAL_ERROR;
    if (why) *why = "unknown error in stanli_log_prob_batch";
  }
  *lp = -std::numeric_limits<double>::infinity();
  return status;
}

// The lowest-numbered failure that one thread saw. When copying the message
// runs out of memory, `fixed` holds a static message instead.
struct BatchFailure {
  int64_t index = -1;
  int status = STANLI_EVAL_OK;
  std::string message;
  const char* fixed = nullptr;

  const char* what() const noexcept {
    return fixed != nullptr ? fixed : message.c_str();
  }
};

// The most points stanli_log_prob_batch accepts with n parameters each: the
// n_draws * n points, the n_draws log densities and the n_draws statuses must
// all have sizes that size_t and ptrdiff_t can hold, on 32-bit targets too.
bool batch_dims_fit(int64_t n_draws, int64_t n) {
  constexpr uint64_t max_bytes = (uint64_t)SIZE_MAX < (uint64_t)PTRDIFF_MAX
                                     ? (uint64_t)SIZE_MAX
                                     : (uint64_t)PTRDIFF_MAX;
  constexpr uint64_t max_elems =
      max_bytes / (sizeof(double) > sizeof(int) ? sizeof(double) : sizeof(int));
  const uint64_t draws = (uint64_t)n_draws;
  if (draws > max_elems) return false;
  return n <= 0 || draws <= max_elems / (uint64_t)n;
}

}  // namespace

int stanli_log_prob_batch(stanli_model* m, const double* q, int64_t n_draws,
                          int jacobian, int n_threads, double* lp, int* status,
                          char* err, size_t err_len) {
  if (m == nullptr || n_draws < 0 || (n_draws > 0 && lp == nullptr)) {
    put_err(err, err_len,
            m == nullptr  ? "null model in stanli_log_prob_batch"
            : n_draws < 0 ? "negative n_draws in stanli_log_prob_batch"
                          : "null lp in stanli_log_prob_batch");
    return STANLI_EVAL_FAILED;
  }
  const int64_t n = m->ex->n_params();
  if (!batch_dims_fit(n_draws, n)) {
    put_err(err, err_len,
            "n_draws in stanli_log_prob_batch is too large: the buffers it "
            "needs would not fit in memory");
    return STANLI_EVAL_FAILED;
  }
  if (n_draws > 0 && n > 0 && q == nullptr) {
    put_err(err, err_len, "null parameter matrix in stanli_log_prob_batch");
    return STANLI_EVAL_FAILED;
  }
  if (n_draws == 0) return STANLI_EVAL_OK;
  const auto fail_all = [&](int code, const char* message) {
    std::fill(lp, lp + n_draws, -std::numeric_limits<double>::infinity());
    if (status != nullptr) std::fill(status, status + n_draws, code);
    put_err(err, err_len, message);
    return code;
  };
  // The executor's stack goes with the calling thread's evaluations, and
  // compiling without the Jacobian can need it as well.
  try {
    stanli::Executor& base = m->executor(jacobian != 0);

    int threads = n_threads < 1 ? 1 : n_threads;
    if ((int64_t)threads > n_draws) threads = (int)n_draws;
    if (!stanli::thread_safe_build()) threads = 1;

    // Copies for the extra threads, each with its own team when the model
    // runs loops on one; a copy that cannot be made means fewer threads.
    std::vector<std::unique_ptr<stanli::ReduceExecutionContext>> teams;
    std::vector<std::unique_ptr<stanli::Executor>> clones;
    for (int t = 1; t < threads; ++t) {
      try {
        auto clone = std::make_unique<stanli::Executor>(base);
        if (m->wants_team()) {
          teams.push_back(std::make_unique<stanli::ReduceExecutionContext>(
              m->threads_per_chain));
          clone->set_reduce_context(teams.back().get());
        }
        clones.push_back(std::move(clone));
      } catch (const std::bad_alloc&) {
        break;
      }
    }
    threads = 1 + (int)clones.size();

    std::vector<BatchFailure> failures((size_t)threads);
    std::atomic<int64_t> next{0};
    // Writes every point that it claims, even when batch_point throws (as
    // copying a message can), so no point is left unwritten or reads as OK.
    const auto work = [&](stanli::Executor& ex,
                          BatchFailure& failure) noexcept {
      for (int64_t d = next++; d < n_draws; d = next++) {
        const bool first = failure.index < 0;
        int code;
        try {
          code = batch_point(ex, q + d * n, n, &lp[d],
                             first ? &failure.message : nullptr);
        } catch (...) {
          lp[d] = -std::numeric_limits<double>::infinity();
          code = STANLI_EVAL_FAILED;
          if (first)
            failure.fixed =
                "stanli_log_prob_batch could not record a point's error "
                "(out of memory?)";
        }
        if (status != nullptr) status[d] = code;
        if (code != STANLI_EVAL_OK && first) {
          failure.index = d;
          failure.status = code;
        }
      }
    };

    if (threads == 1) {
      work(base, failures[0]);
    } else {
      stanli::MessageQueue* const messages =
          stanli::current_thread_message_queue();
      // Declared after everything the workers use, so unwinding joins them
      // first.
      std::vector<std::thread> pool;
      struct JoinAll {
        std::vector<std::thread>& pool;
        ~JoinAll() {
          for (auto& th : pool)
            if (th.joinable()) th.join();
        }
      } join_all{pool};
      const auto x87 = stanli::detail::X87ControlWord::of_this_thread();
      pool.reserve(clones.size());
      for (size_t c = 0; c < clones.size(); ++c) {
        try {
          pool.emplace_back([&, c, x87] {
            // A worker that cannot set itself up leaves its share to the
            // others: points are handed out one at a time, and work() writes
            // every point that it claims without throwing, so this catch
            // only sees failures from before any point was claimed.
            try {
              x87.apply_to_this_thread();
              const stanli::ScopedThreadMessageQueue scoped(messages);
              const stanli::ParallelChainsScope parallel(threads);
              work(*clones[c], failures[c + 1]);
            } catch (...) {
            }
          });
        } catch (const std::system_error&) {
          // The threads that did start, and this one, take the rest.
          break;
        }
      }
      {
        const stanli::ParallelChainsScope parallel(threads);
        work(base, failures[0]);
      }
      for (auto& th : pool) th.join();
    }

    const BatchFailure* first = nullptr;
    for (const BatchFailure& f : failures)
      if (f.index >= 0 && (first == nullptr || f.index < first->index))
        first = &f;
    if (first == nullptr) return STANLI_EVAL_OK;
    put_err(err, err_len, first->what());
    return first->status;
  } catch (const std::exception& e) {
    return fail_all(stanli::is_internal_error(e) ? STANLI_EVAL_INTERNAL_ERROR
                                                 : STANLI_EVAL_FAILED,
                    e.what());
  } catch (...) {
    return fail_all(STANLI_EVAL_INTERNAL_ERROR,
                    "unknown error in stanli_log_prob_batch");
  }
}

int stanli_hessian(stanli_model* m, const double* q, double* lp, double* grad,
                   double* hessian, const stanli_run_callbacks* callbacks,
                   char* err, size_t err_len) {
  stanli_run_callbacks cb;
  if (!read_callbacks(callbacks, &cb, err, err_len)) return 1;
  if (m == nullptr || lp == nullptr ||
      (m->ex->n_params() > 0 && (q == nullptr || hessian == nullptr))) {
    put_err(err, err_len,
            "stanli_hessian needs a model, a point, lp and a Hessian buffer");
    return 1;
  }
  try {
    try {
      stanli::Executor& ex = *m->ex;
      const int64_t n = ex.n_params();
      std::function<bool()> ask;
      if (cb.poll != nullptr) {
        stanli_sample_poll_cb poll = cb.poll;
        void* poll_user = cb.poll_user;
        ask = [poll, poll_user] { return poll(poll_user) != 0; };
      }
      stanli::detail::ThrottledPoll throttle(&ask);
      throttle.check();
      // What the services' model does for a gradient: ask about a stop,
      // then evaluate at x.
      const auto value_and_gradient = [&](const double* x, double* g) {
        throttle.check();
        for (int64_t i = 0; i < n; ++i) ex.params_data()[i] = x[i];
        return ex.gradient(g);
      };
      // Central finite differences of direct double gradients: matches
      // stan::math::internal::finite_diff_hessian_auto's stepsize and
      // symmetrization without 2n+1 nested reverse-mode var tapes.
      Eigen::VectorXd g(n);
      const double value = value_and_gradient(q, g.data());
      // One pair of gradients per coordinate k, with O(n) scratch. Write
      // T(k, j) = (g+_k[j] - g-_k[j]) / (4 eps_k). Each cell (i, j), i <= j,
      // is T(j, i) + T(i, j) in that operand order, as in the dense two-pass
      // form this replaces: row k first keeps T(k, j) for j > k, and the
      // later row j adds T(j, k) on the left. The bits are therefore those of
      // the dense form. A rejection or interrupt leaves `hessian` partly
      // written, which capi.h allows.
      std::vector<double> x((size_t)n);
      std::vector<double> gp((size_t)n);
      std::vector<double> gm((size_t)n);
      if (n > 0) std::copy_n(q, n, x.data());
      static const double cbrt_epsilon =
          std::cbrt(std::numeric_limits<double>::epsilon());
      for (int64_t k = 0; k < n; ++k) {
        const double eps = cbrt_epsilon * std::fmax(1.0, std::fabs(q[k]));
        x[(size_t)k] = q[k] + eps;
        (void)value_and_gradient(x.data(), gp.data());
        x[(size_t)k] = q[k] - eps;
        (void)value_and_gradient(x.data(), gm.data());
        x[(size_t)k] = q[k];
        const double d = 4.0 * eps;
        double* row = hessian + (size_t)k * (size_t)n;
        for (int64_t i = 0; i < k; ++i) {
          double& upper = hessian[(size_t)i * (size_t)n + (size_t)k];
          const double h = (gp[(size_t)i] - gm[(size_t)i]) / d + upper;
          upper = h;
          row[i] = h;
        }
        const double t = (gp[(size_t)k] - gm[(size_t)k]) / d;
        row[k] = t + t;
        for (int64_t j = k + 1; j < n; ++j)
          row[j] = (gp[(size_t)j] - gm[(size_t)j]) / d;
      }
      *lp = value;
      if (grad != nullptr) std::copy_n(g.data(), n, grad);
      return 0;
    } catch (const stanli::detail::Interrupted&) {
      if (cb.interrupted != nullptr) *cb.interrupted = 1;
      return 0;
    }
  } catch (const std::exception& e) {
    put_err(err, err_len, e.what());
    return 1;
  } catch (...) {
    put_err(err, err_len, "unknown error in stanli_hessian");
    return 1;
  }
}

namespace {

void write_output_row(const stanli_model& m, const double* q, double* row,
                      stanli::WaRng& rng, size_t draw) {
  try {
    write_row(m, *m.ex, m.wa_ex.get(), q, row, rng);
  } catch (const std::domain_error&) {
    std::fill(row, row + row_width(m),
              std::numeric_limits<double>::quiet_NaN());
  } catch (const std::exception& e) {
    throw std::runtime_error("write_array failed on draw " +
                             std::to_string(draw) + ": " + e.what());
  }
}

int sample_walnuts_impl(stanli_model* m, uint32_t seed, int chain_id,
                        int warmup, int samples, double max_error,
                        double init_radius, const double* init, double* draws,
                        double* stats, double* values, bool require_draws,
                        stanli_draw_cb cb, void* user,
                        stanli_sample_poll_cb poll, void* poll_user,
                        int* interrupted, char* err, size_t err_len) {
  if (interrupted != nullptr) *interrupted = 0;
  return guarded_interruptible(err, err_len, 1, interrupted, [&] {
    if (m == nullptr) throw std::invalid_argument("null model");
    Rules r;
    r.chain_ids(chain_id, 1);
    r.at_least("warmup", warmup, 0);
    r.at_least("samples", samples, 0);
    r.init_radius(init_radius);
    if (!r.ok()) throw std::invalid_argument(r.problem());
    const int64_t n = m->ex->n_params();
    if (require_draws && samples > 0 && n > 0 && draws == nullptr)
      throw std::invalid_argument("null draws buffer");
    const int64_t width = row_width(*m);
    bool was_interrupted = false;
    stanli::WalnutsConfig cfg;
    cfg.seed = seed;
    cfg.chain_id = chain_id;
    cfg.warmup = warmup;
    cfg.samples = samples;
    if (max_error > 0) cfg.max_error = max_error;
    cfg.init_radius = init_radius;
    cfg.init = init;
    if (poll != nullptr)
      cfg.poll = [poll, poll_user] { return poll(poll_user) != 0; };
    cfg.interrupted = &was_interrupted;
    stanli::WaRng wa_rng(seed, static_cast<unsigned>(chain_id));
    stanli::DrawObserver observe;
    const bool write_in_observe = (cb != nullptr) || (values != nullptr);
    if (write_in_observe) {
      observe = [&](int64_t i, bool wu, const double* q) {
        if (!wu) {
          if (draws != nullptr) copy_doubles(draws + i * n, q, n);
          if (values != nullptr)
            write_output_row(*m, q, values + i * width, wa_rng, (size_t)i);
        }
        if (cb != nullptr) cb((int32_t)i, wu ? 1 : 0, user);
      };
    }
    stanli::SamplerStats sampler_stats;
    auto out = stanli::run_walnuts(*m->ex, cfg,
                                   stats ? &sampler_stats : nullptr, observe);
    if (was_interrupted) {
      if (interrupted != nullptr) *interrupted = 1;
      return 0;
    }
    if (draws != nullptr && !write_in_observe)
      for (size_t s = 0; s < out.size(); ++s)
        copy_doubles(draws + s * n, out[s].data(), n);
    if (stats)
      for (size_t s = 0; s < sampler_stats.rows.size(); ++s)
        std::memcpy(stats + s * STANLI_N_SAMPLER_COLS,
                    sampler_stats.rows[s].data(),
                    sizeof(double) * STANLI_N_SAMPLER_COLS);
    return 0;
  });
}

}  // namespace

void stanli_walnuts_opts_init(stanli_walnuts_opts* o) {
  if (o == nullptr) return;
  *o = stanli_walnuts_opts{};
  o->struct_size = sizeof(stanli_walnuts_opts);
  o->seed = 1;
  o->chain_id = 1;
  o->warmup = 1000;
  o->samples = 1000;
  o->max_error = 0.0;
  o->init_radius = 2.0;
  o->init = nullptr;
}

int stanli_sample_walnuts(stanli_model* m, const stanli_walnuts_opts* opts,
                          double* draws, double* stats, double* values,
                          const stanli_run_callbacks* callbacks, char* err,
                          size_t err_len) {
  if (opts == nullptr) {
    put_err(err, err_len, "null options");
    return 1;
  }
  stanli_walnuts_opts o;
  stanli_run_callbacks cb;
  if (!read_sized_opts(opts, &o, stanli_walnuts_opts_init,
                       "stanli_walnuts_opts", err, err_len) ||
      !read_callbacks(callbacks, &cb, err, err_len))
    return 1;
  return sample_walnuts_impl(m, o.seed, o.chain_id, o.warmup, o.samples,
                             o.max_error, o.init_radius, o.init, draws, stats,
                             values, false, cb.step, cb.step_user, cb.poll,
                             cb.poll_user, cb.interrupted, err, err_len);
}

namespace {

int run_pathfinder_impl(stanli_model* m, uint32_t seed, int chain_id,
                        int num_draws, double* draws, double* lp,
                        double* lp_approx, double* values, double* summary,
                        stanli_path_cb cb, void* user,
                        stanli_sample_poll_cb poll, void* poll_user,
                        int* interrupted, char* err, size_t err_len) {
  if (interrupted != nullptr) *interrupted = 0;
  return guarded_interruptible(err, err_len, 1, interrupted, [&] {
    if (m == nullptr) throw std::invalid_argument("null model");
    Rules rules;
    rules.chain_ids(chain_id, 1);
    rules.at_least("num_draws", num_draws, 1);
    if (!rules.ok()) throw std::invalid_argument(rules.problem());
    stanli::PathfinderConfig cfg;
    cfg.seed = seed;
    cfg.chain_id = chain_id;
    cfg.num_draws = num_draws;
    if (poll != nullptr)
      cfg.poll = [poll, poll_user] { return poll(poll_user) != 0; };
    stanli::PathObserver observe;
    if (cb) {
      observe = [&](const stanli::PathIterate& it) {
        cb((int32_t)it.iter, it.lp, user);
      };
    }
    stanli::PathfinderResult r = stanli::run_pathfinder(*m->ex, cfg, observe);
    if (r.interrupted) {
      if (interrupted != nullptr) *interrupted = 1;
      return 0;
    }
    if (r.return_code != 0) {
      put_err(err, err_len,
              r.message.empty() ? "pathfinder failed" : r.message.c_str());
      return r.return_code;
    }
    const int64_t n = m->ex->n_params();
    const int64_t width = row_width(*m);
    stanli::WaRng wa_rng(seed, static_cast<unsigned>(chain_id));
    for (size_t s = 0; s < r.draws.size(); ++s) {
      if (poll != nullptr && poll(poll_user) != 0) {
        if (interrupted != nullptr) *interrupted = 1;
        return 0;
      }
      if (draws) copy_doubles(draws + s * n, r.draws[s].data(), n);
      if (values)
        write_output_row(*m, r.draws[s].data(), values + s * width, wa_rng, s);
      if (lp) lp[s] = r.lp[s];
      if (lp_approx) lp_approx[s] = r.lp_approx[s];
    }
    if (summary) {
      summary[STANLI_PATHFINDER_KHAT] = r.khat;
      summary[STANLI_PATHFINDER_SELECTED_ITER] = r.selected_iter;
      summary[STANLI_PATHFINDER_SELECTED_ELBO] = r.selected_elbo;
      summary[STANLI_PATHFINDER_ELAPSED_MS] = r.elapsed_ms;
    }
    return 0;
  });
}

}  // namespace

int stanli_run_pathfinder(stanli_model* m, uint32_t seed, int chain_id,
                          int num_draws, double* draws, double* lp,
                          double* lp_approx, double* values, double* summary,
                          const stanli_run_callbacks* callbacks, char* err,
                          size_t err_len) {
  stanli_run_callbacks cb;
  if (!read_callbacks(callbacks, &cb, err, err_len)) return 1;
  return run_pathfinder_impl(m, seed, chain_id, num_draws, draws, lp, lp_approx,
                             values, summary, cb.path, cb.path_user, cb.poll,
                             cb.poll_user, cb.interrupted, err, err_len);
}

void stanli_pathfinder_init_opts_init(stanli_pathfinder_init_opts* o) {
  if (o == nullptr) return;
  *o = stanli_pathfinder_init_opts{};
  o->struct_size = sizeof(stanli_pathfinder_init_opts);
  const stanli::PathfinderConfig d;
  o->num_iterations = d.num_iterations;
  o->num_elbo_draws = d.num_elbo_draws;
  o->history_size = d.history_size;
  o->init_radius = d.init_radius;
}

int stanli_pathfinder_init_opts_check(const stanli_pathfinder_init_opts* o,
                                      char* err, size_t err_len) {
  Rules rules;
  if (o == nullptr) {
    put_err(err, err_len, "null pathfinder init options");
    return 1;
  }
  rules.at_least("num_iterations", o->num_iterations, 1);
  rules.at_least("num_elbo_draws", o->num_elbo_draws, 1);
  rules.at_least("history_size", o->history_size, 1);
  rules.init_radius(o->init_radius);
  return rules.report(err, err_len);
}

int stanli_pathfinder_inits(stanli_model* m, uint32_t seed, int chain_id,
                            int chains, const stanli_pathfinder_init_opts* opts,
                            double* inits,
                            const stanli_run_callbacks* callbacks, char* err,
                            size_t err_len) {
  stanli_pathfinder_init_opts init_opts;
  stanli_run_callbacks cb;
  if (!read_sized_opts(opts, &init_opts, stanli_pathfinder_init_opts_init,
                       "stanli_pathfinder_init_opts", err, err_len) ||
      !read_callbacks(callbacks, &cb, err, err_len))
    return 1;
  return guarded_interruptible(err, err_len, 1, cb.interrupted, [&] {
    if (m == nullptr) throw std::invalid_argument("null model");
    Rules rules;
    rules.at_least("chains", chains, 1);
    rules.chain_ids(chain_id, 1);
    if (!rules.ok()) throw std::invalid_argument(rules.problem());
    char opt_err[256] = "";
    if (stanli_pathfinder_init_opts_check(&init_opts, opt_err,
                                          sizeof opt_err) != 0)
      throw std::invalid_argument(opt_err);

    stanli::PathfinderConfig cfg;
    cfg.seed = seed;
    cfg.chain_id = chain_id;
    cfg.num_draws = chains;
    cfg.num_iterations = init_opts.num_iterations;
    cfg.num_elbo_draws = init_opts.num_elbo_draws;
    cfg.history_size = init_opts.history_size;
    cfg.init_radius = init_opts.init_radius;
    if (cb.poll != nullptr) {
      stanli_sample_poll_cb poll = cb.poll;
      void* poll_user = cb.poll_user;
      cfg.poll = [poll, poll_user] { return poll(poll_user) != 0; };
    }
    stanli::PathObserver observe;
    if (cb.path != nullptr) {
      stanli_path_cb path = cb.path;
      void* path_user = cb.path_user;
      observe = [path, path_user](const stanli::PathIterate& it) {
        path((int32_t)it.iter, it.lp, path_user);
      };
    }
    stanli::PathfinderResult r = stanli::run_pathfinder(*m->ex, cfg, observe);
    if (r.interrupted) {
      if (cb.interrupted != nullptr) *cb.interrupted = 1;
      return 0;
    }
    if (r.return_code != 0) {
      put_err(err, err_len,
              r.message.empty() ? "pathfinder failed" : r.message.c_str());
      return r.return_code;
    }

    const int64_t n = m->ex->n_params();
    if ((int)r.draws.size() != chains)
      throw std::runtime_error(
          "pathfinder returned an unexpected number of draws");
    for (int c = 0; c < chains; ++c) {
      if ((int64_t)r.draws[(size_t)c].size() != n)
        throw std::runtime_error(
            "pathfinder returned a draw of the wrong size");
      if (n > 0) {
        if (inits == nullptr) throw std::invalid_argument("null inits buffer");
        std::memcpy(inits + (int64_t)c * n, r.draws[(size_t)c].data(),
                    sizeof(double) * (size_t)n);
      }
    }
    return 0;
  });
}

int stanli_pathfinder_mean(stanli_model* m, uint32_t seed, int chain_id,
                           int num_draws, double* mean_out,
                           const stanli_run_callbacks* callbacks, char* err,
                           size_t err_len) {
  stanli_run_callbacks cb;
  if (!read_callbacks(callbacks, &cb, err, err_len)) return 1;
  return guarded_interruptible(err, err_len, 1, cb.interrupted, [&] {
    if (m == nullptr) throw std::invalid_argument("null model");
    const int64_t n = m->ex->n_params();
    if (num_draws == 0) num_draws = stanli::laplace::pathfinder_start_draws(n);
    Rules rules;
    rules.chain_ids(chain_id, 1);
    rules.at_least("num_draws", num_draws, 1);
    if (!rules.ok()) throw std::invalid_argument(rules.problem());

    if (n > 0 && mean_out == nullptr)
      throw std::invalid_argument("null mean_out buffer");

    stanli::PathfinderConfig cfg;
    cfg.seed = seed;
    cfg.chain_id = chain_id;
    cfg.num_draws = num_draws;
    if (cb.poll != nullptr) {
      stanli_sample_poll_cb poll = cb.poll;
      void* poll_user = cb.poll_user;
      cfg.poll = [poll, poll_user] { return poll(poll_user) != 0; };
    }
    stanli::PathfinderResult r = stanli::run_pathfinder(*m->ex, cfg, {});
    if (r.interrupted) {
      if (cb.interrupted != nullptr) *cb.interrupted = 1;
      return 0;
    }
    if (r.return_code != 0) {
      put_err(err, err_len,
              r.message.empty() ? "pathfinder failed" : r.message.c_str());
      return r.return_code;
    }

    const int64_t n_finite = stanli::finite_draw_mean(r.draws, n, mean_out);
    if (n_finite == 0) {
      put_err(err, err_len,
              "Pathfinder returned no finite draws; pass init to choose the "
              "starting point");
      return 1;
    }
    return 0;
  });
}

int stanli_pathfinder_start_draws(int64_t n_unconstrained) {
  return stanli::laplace::pathfinder_start_draws(n_unconstrained);
}

void stanli_sample_opts_init(stanli_sample_opts* o) {
  if (o == nullptr) return;
  *o = stanli_sample_opts{};
  o->struct_size = sizeof(stanli_sample_opts);
  o->seed = 1;
  o->chains = 4;
  o->chain_id = 1;
  o->warmup = 1000;
  o->samples = 1000;
  o->thin = 1;
  o->delta = 0.8;
  o->max_depth = 10;
  o->save_warmup = 0;
  o->init_radius = 2.0;
  o->inits = nullptr;
  o->num_threads = 1;
  o->resume_in = nullptr;
  o->resume_in_len = nullptr;
  o->resume_out = nullptr;
  o->refresh = 0;
  o->compute_values = 0;
  o->log_messages = 1;
  o->allow_relaxed = 0;
}

void stanli_sample_report_init(stanli_sample_report* r) {
  if (r == nullptr) return;
  *r = stanli_sample_report{};
  r->struct_size = sizeof(stanli_sample_report);
}

static int sample_opts_check_impl(const stanli_sample_opts* o,
                                  bool allow_small_delta, char* err,
                                  size_t err_len) {
  if (o == nullptr) {
    put_err(err, err_len, "null options");
    return 1;
  }
  Rules r;
  r.at_least("chains", o->chains, 1);
  r.at_least("warmup", o->warmup, 0);
  r.at_least("samples", o->samples, 0);
  r.at_least("thin", o->thin, 1);
  if (allow_small_delta)
    r.require(o->delta > 0.0 && o->delta < 1.0,
              "delta must be a number > 0 and < 1");
  else
    r.require(o->delta >= 0.1 && o->delta < 1.0,
              "delta must be a number >= 0.1 and < 1");
  r.at_least("max_depth", o->max_depth, 1);
  r.init_radius(o->init_radius);
  r.chain_ids(o->chain_id, o->chains);
  return r.report(err, err_len);
}

int stanli_sample_opts_check(const stanli_sample_opts* o, char* err,
                             size_t err_len) {
  return sample_opts_check_impl(o, false, err, err_len);
}

static int sample_check_impl(const stanli_sample_opts* o,
                             const stanli_metric_opts* metric,
                             const stanli_adapt_opts* adapt,
                             bool allow_small_delta, char* err,
                             size_t err_len) {
  if (sample_opts_check_impl(o, allow_small_delta, err, err_len) != 0) return 1;
  if (adapt != nullptr && stanli_adapt_opts_check(adapt, err, err_len) != 0)
    return 1;
  stanli_metric_opts defaults;
  stanli_metric_opts_init(&defaults);
  const stanli_metric_opts& mo = metric != nullptr ? *metric : defaults;
  Rules r;
  r.require(mo.metric == STANLI_METRIC_UNIT ||
                mo.metric == STANLI_METRIC_DIAG ||
                mo.metric == STANLI_METRIC_DENSE,
            "metric must be STANLI_METRIC_UNIT, STANLI_METRIC_DIAG or "
            "STANLI_METRIC_DENSE");
  // A continued run has no warmup and no adaptation by definition.
  // The streaming path accepts warmup == 0 with adapt_engaged nonzero to match
  // run_nuts_chains and the CLI (which still runs init_stepsize).
  r.require(allow_small_delta || o->resume_in != nullptr ||
                mo.adapt_engaged == 0 || o->warmup > 0,
            "warmup must be an integer >= 1 when adaptation is engaged; set "
            "adapt_engaged to 0 to sample without warmup");
  return r.report(err, err_len);
}

int stanli_sample_check(const stanli_sample_opts* o,
                        const stanli_metric_opts* metric, char* err,
                        size_t err_len) {
  return sample_check_impl(o, metric, nullptr, false, err, err_len);
}

int64_t stanli_n_stored_draws(const stanli_sample_opts* o) {
  if (o == nullptr) return 0;
  const int64_t thin = o->thin > 0 ? (int64_t)o->thin : 1;
  const int64_t offset =
      o->resume_in != nullptr && o->resume_in_len != nullptr
          ? resume_offset(o->resume_in[0], o->resume_in_len[0])
          : 0;
  const int64_t samples = o->samples > 0 ? (int64_t)o->samples : 0;
  const int64_t warmup = o->warmup > 0 ? (int64_t)o->warmup : 0;
  // Ceiling division without overflow: transition 0 is always stored, so a run
  // of 5 transitions thinned by 2 keeps 3 rows (0, 2, 4), not 2. A continued
  // run keeps the multiples of thin in [offset, offset + samples).
  const auto kept_before = [thin](int64_t t) -> int64_t {
    return t <= 0 ? 0 : (t - 1) / thin + 1;
  };
  const int64_t kept_samples =
      kept_before(offset + samples) - kept_before(offset);
  const int64_t kept_warmup = o->save_warmup ? kept_before(warmup) : 0;
  return kept_samples + kept_warmup;
}

size_t stanli_resume_size(const stanli_model* m) {
  return m != nullptr ? resume_size(m->ex->n_params()) : 0;
}

int stanli_thread_safe(void) { return stanli::thread_safe_build() ? 1 : 0; }

int stanli_accelerated_kernels(void) {
  return stanli::accelerated_kernels_active() ? 1 : 0;
}

int stanli_reduce_sum_count(const stanli_model* m) {
  return m == nullptr ? 0 : m->reduce_sum_count;
}

void stanli_parfor_dispatch_counts(int64_t* team, int64_t* serial,
                                   int64_t* auto_probe,
                                   int64_t* auto_declined) {
  const stanli::ParForDispatchCounts c = stanli::parfor_dispatch_counts();
  if (team != nullptr) *team = c.team;
  if (serial != nullptr) *serial = c.serial;
  if (auto_probe != nullptr) *auto_probe = c.auto_probe;
  if (auto_declined != nullptr) *auto_declined = c.auto_declined;
}

int stanli_auto_threads_per_chain(int concurrent_chains) {
  return stanli::auto_threads_per_chain(concurrent_chains,
                                        stanli::performance_cores());
}

int64_t stanli_n_reduce_sum_fallbacks(const stanli_model* m) {
  return m == nullptr ? 0 : (int64_t)m->reduce_sum_fallbacks.size();
}

const char* stanli_reduce_sum_fallback(const stanli_model* m, int64_t i) {
  if (m == nullptr || i < 0 || i >= (int64_t)m->reduce_sum_fallbacks.size())
    return nullptr;
  return m->reduce_sum_fallbacks[(size_t)i].c_str();
}

const char* stanli_sampler_column_name(int i) {
  static const char* kNames[STANLI_N_SAMPLER_COLS] = {
      "lp__",         "accept_stat__", "stepsize__", "treedepth__",
      "n_leapfrog__", "divergent__",   "energy__"};
  if (i < 0 || i >= STANLI_N_SAMPLER_COLS) return nullptr;
  return kNames[i];
}

int stanli_n_sampler_columns(void) { return STANLI_N_SAMPLER_COLS; }

const char* stanli_summary_stat_name(int i) {
  static const char* kNames[STANLI_N_SUMMARY_STATS] = {
      "mean", "mcse_mean", "sd",       "mcse_sd",  "q5",
      "q50",  "q95",       "ess_bulk", "ess_tail", "r_hat"};
  if (i < 0 || i >= STANLI_N_SUMMARY_STATS) return nullptr;
  return kNames[i];
}

int stanli_n_summary_stats(void) { return STANLI_N_SUMMARY_STATS; }

void stanli_metric_opts_init(stanli_metric_opts* o) {
  if (o == nullptr) return;
  *o = stanli_metric_opts{};
  o->struct_size = sizeof(stanli_metric_opts);
  o->metric = STANLI_METRIC_DIAG;
  o->step_size = 1.0;
  o->adapt_engaged = 1;
  o->adapt_metric = 1;
}

void stanli_adapt_opts_init(stanli_adapt_opts* o) {
  if (o == nullptr) return;
  *o = stanli_adapt_opts{};
  o->struct_size = sizeof(stanli_adapt_opts);
  o->gamma = 0.05;
  o->kappa = 0.75;
  o->t0 = 10.0;
  o->init_buffer = 75;
  o->term_buffer = 50;
  o->window = 25;
  o->stepsize_jitter = 0.0;
}

int stanli_adapt_opts_check(const stanli_adapt_opts* o, char* err,
                            size_t err_len) {
  if (o == nullptr) {
    put_err(err, err_len, "null adapt options");
    return 1;
  }
  Rules r;
  r.positive("gamma", o->gamma);
  r.positive("kappa", o->kappa);
  r.positive("t0", o->t0);
  r.at_least("init_buffer", o->init_buffer, 0);
  r.at_least("term_buffer", o->term_buffer, 0);
  r.at_least("window", o->window, 1);
  r.require(std::isfinite(o->stepsize_jitter) && o->stepsize_jitter >= 0.0 &&
                o->stepsize_jitter <= 1.0,
            "stepsize_jitter must be a number from 0 to 1");
  return r.report(err, err_len);
}

void stanli_model_threading_info_init(stanli_model_threading_info* out) {
  if (out == nullptr) return;
  *out = stanli_model_threading_info{};
  out->struct_size = sizeof(stanli_model_threading_info);
  out->reduce_sum_notice = "";
}

void stanli_model_get_threading_info(const stanli_model* m,
                                     stanli_model_threading_info* out) {
  if (out == nullptr || out->struct_size < sizeof(size_t)) return;
  const size_t cap =
      std::min(out->struct_size, sizeof(stanli_model_threading_info));
  stanli_model_threading_info tmp{};
  tmp.struct_size = cap;
  tmp.reduce_sum_notice = "";
  if (m != nullptr) {
    tmp.threads_per_chain = m->threads_per_chain;
    tmp.threads_auto = m->threads_auto ? 1 : 0;
    tmp.reduce_sum_count = m->reduce_sum_count;
    tmp.row_chunk_count = m->row_chunk_count;
    tmp.parfor_count = m->parfor_count;
    tmp.stan_num_threads_pinned = stanli::stan_num_threads_pinned() ? 1 : 0;
    tmp.reduce_sum_notice = m->cm.reduce_sum_notice.c_str();
  }
  std::memcpy(out, &tmp, cap);
}

static int sample_multi_impl(
    stanli_model* m, const stanli_sample_opts* opts,
    const stanli_metric_opts* metric, const stanli_adapt_opts* adapt,
    int refresh, bool compute_values, bool log_messages, double* draws,
    double* stats, double* values, stanli_sample_draw_cb draw_cb,
    void* draw_user, stanli_sample_progress_cb progress, void* progress_user,
    stanli_sample_poll_cb poll, void* poll_user, int* interrupted,
    stanli_sample_report* reports, int64_t* n_grad_evals, double* setup_seconds,
    bool allow_small_delta, char* err, size_t err_len) {
  return guarded_interruptible(err, err_len, -1, interrupted, [&] {
    const auto impl_start = setup_seconds != nullptr
                                ? std::chrono::steady_clock::now()
                                : std::chrono::steady_clock::time_point{};
    if (setup_seconds != nullptr) *setup_seconds = 0.0;
    if (interrupted != nullptr) *interrupted = 0;
    if (m == nullptr) {
      put_err(err, err_len, "null model");
      return -1;
    }
    if (opts == nullptr) {
      put_err(err, err_len, "null options");
      return -1;
    }
    stanli_metric_opts defaults;
    stanli_metric_opts_init(&defaults);
    const stanli_metric_opts& mo = metric != nullptr ? *metric : defaults;
    stanli_adapt_opts adapt_defaults;
    stanli_adapt_opts_init(&adapt_defaults);
    const stanli_adapt_opts& ao = adapt != nullptr ? *adapt : adapt_defaults;
    if (refresh < 0) {
      put_err(err, err_len, "refresh must be nonnegative");
      return -1;
    }
    if (sample_check_impl(opts, metric, adapt, allow_small_delta, err,
                          err_len) != 0)
      return -1;
    const int n_chains = opts->chains;
    const int64_t n = m->ex->n_params();
    const int64_t n_stored = stanli_n_stored_draws(opts);
    if (reports != nullptr)
      for (int c = 0; c < n_chains; ++c) reports[c] = stanli_sample_report{};
    if (n_grad_evals != nullptr)
      for (int c = 0; c < n_chains; ++c) n_grad_evals[c] = 0;

    std::vector<stanli::ChainState> resumes;
    int64_t sample_offset = 0;
    if (opts->resume_in != nullptr) {
      if (opts->resume_in_len == nullptr)
        throw std::invalid_argument("resume_in needs resume_in_len");
      if (opts->warmup != 0)
        throw std::invalid_argument(
            "warmup must be 0 when continuing from resume records");
      if (opts->inits != nullptr)
        throw std::invalid_argument(
            "inits cannot be combined with resume records, which carry the "
            "starting point");
      for (int c = 0; c < n_chains; ++c) {
        int64_t transitions = 0;
        resumes.push_back(read_resume(*m, c, opts->resume_in[c],
                                      opts->resume_in_len[c], &transitions));
        if (c == 0)
          sample_offset = transitions;
        else if (transitions != sample_offset)
          throw std::invalid_argument(
              "resume records disagree on the transitions done so far (" +
              std::to_string(sample_offset) + " and " +
              std::to_string(transitions) + ")");
      }
    }

    stanli::NutsConfig cfg;
    cfg.seed = opts->seed;
    cfg.chain_id = opts->chain_id;
    cfg.warmup = opts->warmup;
    cfg.samples = opts->samples;
    cfg.thin = opts->thin;
    cfg.delta = opts->delta;
    cfg.gamma = ao.gamma;
    cfg.kappa = ao.kappa;
    cfg.t0 = ao.t0;
    cfg.init_buffer = ao.init_buffer;
    cfg.term_buffer = ao.term_buffer;
    cfg.window = ao.window;
    cfg.stepsize_jitter = ao.stepsize_jitter;
    cfg.max_depth = opts->max_depth;
    cfg.save_warmup = opts->save_warmup != 0;
    cfg.init_radius = opts->init_radius;
    // CmdStan's refresh controls only the progress lines.
    cfg.log_messages = log_messages;
    cfg.sample_offset = sample_offset;
    struct FlushStdout {
      ~FlushStdout() {
#ifndef STANLI_NO_STDIO
        std::fflush(stdout);
#endif
      }
    } flush_stdout;
    if (refresh > 0 && m->threads_per_chain > 1 && !m->wants_team()) {
      std::string note =
          "Note: threads_per_chain = " + std::to_string(m->threads_per_chain) +
          " has no effect on this model";
      if (m->reduce_sum_fallbacks.empty()) {
        note += ", which has no reduce_sum call to run in parallel.";
      } else {
        note += ", because its reduce_sum calls run on one thread (";
        for (size_t i = 0; i < m->reduce_sum_fallbacks.size(); ++i)
          note += (i ? "; " : "") + m->reduce_sum_fallbacks[i];
        note += ").";
      }
      stanli::emit_message(note);
    }
    switch (mo.metric) {
      case STANLI_METRIC_UNIT:
        cfg.metric = stanli::Metric::Unit;
        break;
      case STANLI_METRIC_DIAG:
        cfg.metric = stanli::Metric::Diag;
        break;
      default:
        cfg.metric = stanli::Metric::Dense;
        break;
    }
    cfg.step_size = mo.step_size;
    cfg.adapt = mo.adapt_engaged != 0 && resumes.empty();
    cfg.adapt_metric = mo.adapt_metric != 0;
    const int64_t metric_len = cfg.metric == stanli::Metric::Unit    ? 0
                               : cfg.metric == stanli::Metric::Dense ? n * n
                                                                     : n;
    for (int c = 0; c < n_chains; ++c) {
      stanli::NutsConfig probe = cfg;
      probe.inv_metric =
          mo.inv_metric != nullptr ? mo.inv_metric + c * metric_len : nullptr;
      if (!resumes.empty()) probe.step_size = resumes[(size_t)c].step_size;
      stanli::validate_metric_config(probe, n);
    }

    // Chain 0 samples on the model's own executor; the rest get clones.
    // Teams outlive the clones that borrow them. Chain 0 already owns a team.
    const bool cran_limit = stanli::cran_limit_cores();
    const int req_threads = cran_limit
                                ? std::min(2, std::max(1, opts->num_threads))
                                : std::max(1, opts->num_threads);
    const int max_workers =
        stanli::thread_safe_build() ? std::min(n_chains, req_threads) : 1;
    std::vector<std::unique_ptr<stanli::ReduceExecutionContext>> reduce_teams;
    std::vector<std::unique_ptr<stanli::ReduceExecutionContext>> spare_teams;
    auto clones = stanli::clone_executors(*m->ex, n_chains - 1);
    // Chain 0's own context comes back when the run ends.
    struct RestoreContext {
      stanli::Executor& ex;
      stanli::ReduceExecutionContext* context;
      bool active = false;
      ~RestoreContext() {
        if (active) ex.set_reduce_context(context);
      }
    } restore_context{*m->ex, m->reduce_team.get()};
    if (m->wants_team()) {
      const int chain_team_threads =
          cran_limit
              ? (max_workers >= 2 ? 1 : std::min(2, m->threads_per_chain))
              : m->threads_per_chain;
      if (cran_limit && max_workers >= 2 && m->reduce_team != nullptr) {
        restore_context.active = true;
        m->ex->set_reduce_context(nullptr);
      }
      for (auto& clone : clones) {
        if (chain_team_threads > 1) {
          reduce_teams.push_back(
              std::make_unique<stanli::ReduceExecutionContext>(
                  chain_team_threads));
          clone->set_reduce_context(reduce_teams.back().get());
        } else {
          clone->set_reduce_context(nullptr);
        }
      }
    }
    std::vector<stanli::Executor*> execs;
    execs.push_back(m->ex.get());
    for (auto& c : clones) execs.push_back(c.get());
    // threads_per_chain on auto: when the chains that run at once leave
    // cores free, each chain gets a context whose team only outlined loops
    // use, and only once a loop measures as long (parfor_loop.hpp). A model
    // without such a loop, STAN_NUM_THREADS in the environment, or a build
    // without threads gets nothing.
    if (stanli::thread_safe_build() && m->threads_auto && m->parfor_count > 0 &&
        !stanli::stan_num_threads_pinned()) {
      // The chains of other sampling calls that run now count too; each
      // team also shares the cores with every chain that runs when it
      // dispatches (row_threads).
      const int concurrent = max_workers + stanli::running_chains();
      const int spare = stanli_auto_threads_per_chain(concurrent);
      if (spare > 1) {
        // Every context exists before any executor borrows one, and the
        // guard is armed before the first does, so an exception here never
        // leaves chain 0's executor holding a freed context.
        spare_teams.reserve(execs.size());
        for (size_t c = 0; c < execs.size(); ++c)
          spare_teams.push_back(
              std::make_unique<stanli::ReduceExecutionContext>(
                  spare, stanli::ReduceExecutionContext::ParForOnly{}));
        restore_context.active = true;
        for (size_t c = 0; c < execs.size(); ++c)
          execs[c]->set_reduce_context(spare_teams[c].get());
      }
    }

    stanli::ChainProgressObserver progress_observer;
    if (progress != nullptr && refresh > 0) {
      progress_observer = [&](int chain, int64_t i, bool warmup, int64_t ndiv,
                              int64_t ntd) {
        const int64_t completed =
            warmup ? i + 1 : (int64_t)cfg.warmup + sample_offset + i + 1;
        progress(cfg.chain_id + chain, completed,
                 (int64_t)cfg.warmup + sample_offset + cfg.samples,
                 warmup ? 1 : 0, ndiv, ntd, progress_user);
      };
    }

    std::function<bool()> poll_fn;
    if (poll != nullptr)
      poll_fn = [poll, poll_user] { return poll(poll_user) != 0; };

    const int64_t width = row_width(*m);
    const bool want_values =
        values != nullptr || (draw_cb != nullptr && compute_values);
    const bool need_scratch =
        values == nullptr && draw_cb != nullptr && compute_values && width > 0;
    struct WaSlot {
      stanli::Executor* ex = nullptr;
      std::vector<double> buf;
    };
    std::vector<std::unique_ptr<stanli::Executor>> wa_clones;
    std::vector<WaSlot> wa_slots;
    std::vector<WaSlot*> wa_pool;
    // Only as many write_array executors as concurrent worker threads can run
    // at once, bounded by the 1 GiB copy budget when sharing is not forced.
    const bool share_wa =
        m->wa_ex && stanli::share_across_chains(*m->wa_ex, max_workers);
    int wa_pool_size = 0;
    if (want_values && (m->wa_ex || need_scratch)) {
      if (m->wa_ex && share_wa) {
        const char* forced = stanli::debug_env("STANLI_SHARE_WRITE_ARRAY");
        if (forced != nullptr && forced[0] == '1') {
          wa_pool_size = 1;
        } else {
          constexpr int64_t kCopyBudget = int64_t{1} << 30;
          const int64_t per_copy =
              std::max<int64_t>(1, m->wa_ex->storage_bytes());
          const int64_t extra = kCopyBudget / per_copy;
          wa_pool_size = std::min(
              max_workers,
              static_cast<int>(std::min<int64_t>(max_workers, extra + 1)));
        }
      } else {
        wa_pool_size = max_workers;
      }
      wa_slots.resize((size_t)wa_pool_size);
      wa_pool.reserve((size_t)wa_pool_size);
      for (int k = 0; k < wa_pool_size; ++k) {
        if (m->wa_ex) {
          if (k == 0) {
            wa_slots[(size_t)k].ex = m->wa_ex.get();
          } else {
            wa_clones.push_back(std::make_unique<stanli::Executor>(*m->wa_ex));
            wa_slots[(size_t)k].ex = wa_clones.back().get();
          }
        }
        if (need_scratch) wa_slots[(size_t)k].buf.resize((size_t)width);
        wa_pool.push_back(&wa_slots[(size_t)k]);
      }
    }
    std::mutex wa_mu;
    std::condition_variable wa_cv;
    const auto checkout_wa = [&]() -> WaSlot* {
      if (wa_pool_size <= 0) return nullptr;
      if (max_workers <= 1) return wa_pool[0];
      std::unique_lock<std::mutex> lk(wa_mu);
      wa_cv.wait(lk, [&] { return !wa_pool.empty(); });
      WaSlot* slot = wa_pool.back();
      wa_pool.pop_back();
      return slot;
    };
    const auto checkin_wa = [&](WaSlot* slot) {
      if (slot == nullptr || max_workers <= 1) return;
      {
        std::lock_guard<std::mutex> lk(wa_mu);
        wa_pool.push_back(slot);
      }
      wa_cv.notify_one();
    };

    // Every stored draw goes straight into the caller's buffers or callback,
    // so no copy of the run is held beside them.
    cfg.retain_draws = false;
    stanli::StoredDrawWriter writer;
    if (draws != nullptr || stats != nullptr || values != nullptr ||
        draw_cb != nullptr)
      writer = [&](int c, int64_t row, const double* q, stanli::WaRng& rng,
                   const stanli::SamplerRow& sampler_row) {
        if (row >= n_stored) return;
        const int64_t at = (int64_t)c * n_stored + row;
        if (draws != nullptr) copy_doubles(draws + at * n, q, n);
        if (stats != nullptr)
          std::memcpy(stats + at * STANLI_N_SAMPLER_COLS, sampler_row.data(),
                      sizeof(double) * STANLI_N_SAMPLER_COLS);
        if (!want_values) {
          if (draw_cb != nullptr)
            draw_cb(c, row, n > 0 ? q : nullptr, sampler_row.data(), nullptr, 0,
                    nullptr, draw_user);
          return;
        }
        WaSlot* slot = checkout_wa();
        struct WaGuard {
          const decltype(checkin_wa)& fn;
          WaSlot* slot;
          ~WaGuard() { fn(slot); }
        } wa_guard{checkin_wa, slot};
        double* out = values != nullptr ? values + at * width
                      : slot != nullptr && !slot->buf.empty() ? slot->buf.data()
                                                              : nullptr;
        const char* wa_error = nullptr;
        std::string wa_error_msg;
        try {
          write_row(*m, *execs[(size_t)c], slot != nullptr ? slot->ex : nullptr,
                    q, out, rng);
        } catch (const std::domain_error& e) {
          // Match the CLI: a rejected output row does not discard the chain
          // or restore any randomness consumed before the rejection.
          if (width > 0)
            std::fill(out, out + width,
                      std::numeric_limits<double>::quiet_NaN());
          wa_error_msg = e.what();
          wa_error = wa_error_msg.c_str();
        } catch (const std::exception& e) {
          throw std::runtime_error("write_array failed on draw " +
                                   std::to_string(row) + ": " + e.what());
        }
        if (draw_cb != nullptr)
          draw_cb(c, row, n > 0 ? q : nullptr, sampler_row.data(), out, width,
                  wa_error, draw_user);
      };

    if (setup_seconds != nullptr)
      *setup_seconds = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - impl_start)
                           .count();
    const int64_t chain0_grad0 = m->ex->n_grad_evals();
    std::vector<stanli::ChainResult> res = stanli::run_nuts_chains(
        execs, cfg, req_threads, progress_observer, refresh, poll_fn, writer,
        opts->inits, mo.inv_metric, resumes.empty() ? nullptr : resumes.data());

    int failed = 0;
    std::string first_error;
    for (int c = 0; c < n_chains; ++c) {
      const auto& r = res[(size_t)c];
      if (n_grad_evals != nullptr)
        n_grad_evals[c] =
            execs[(size_t)c]->n_grad_evals() - (c == 0 ? chain0_grad0 : 0);
      if (reports != nullptr) {
        reports[c].warmup_seconds = r.report.warmup_seconds;
        reports[c].sampling_seconds = r.report.sampling_seconds;
        reports[c].n_divergent = r.report.n_divergent;
        reports[c].n_max_treedepth = r.report.n_max_treedepth;
      }
      if (interrupted != nullptr && r.report.interrupted) *interrupted = 1;
      if (r.error.empty()) {
        if (opts->resume_out != nullptr)
          write_resume(opts->resume_out + (size_t)c * resume_size(n), *m,
                       sample_offset + r.report.sample_transitions,
                       r.report.end);
        if (mo.adapted_step_size != nullptr)
          mo.adapted_step_size[c] = r.report.step_size;
        if (mo.adapted_inv_metric != nullptr && metric_len > 0 &&
            (int64_t)r.report.inv_metric.size() == metric_len)
          std::memcpy(mo.adapted_inv_metric + c * metric_len,
                      r.report.inv_metric.data(),
                      sizeof(double) * (size_t)metric_len);
      }
      if (!r.error.empty() && failed++ == 0)
        first_error =
            "chain " + std::to_string(cfg.chain_id + c) + ": " + r.error;
    }
    if (failed) put_err(err, err_len, first_error.c_str());
    return failed;
  });
}

int stanli_sample(stanli_model* m, const stanli_sample_opts* opts,
                  const stanli_metric_opts* metric,
                  const stanli_adapt_opts* adapt, double* draws, double* stats,
                  double* values, const stanli_run_callbacks* callbacks,
                  stanli_sample_report* reports, char* err, size_t err_len) {
  if (opts == nullptr) {
    put_err(err, err_len, "null options");
    return -1;
  }
  stanli_sample_opts o;
  stanli_metric_opts mo;
  stanli_adapt_opts ao;
  stanli_run_callbacks cb;
  if (!read_sized_opts(opts, &o, stanli_sample_opts_init, "stanli_sample_opts",
                       err, err_len) ||
      !read_sized_opts(metric, &mo, stanli_metric_opts_init,
                       "stanli_metric_opts", err, err_len) ||
      !read_sized_opts(adapt, &ao, stanli_adapt_opts_init, "stanli_adapt_opts",
                       err, err_len) ||
      !read_callbacks(callbacks, &cb, err, err_len))
    return -1;
  size_t report_stride = 0;
  if (reports != nullptr && o.chains > 0 &&
      !check_report_size(reports, (size_t)o.chains, &report_stride,
                         "stanli_sample_report", err, err_len))
    return -1;
  const int n_chains = o.chains > 0 ? o.chains : 0;
  std::vector<int64_t> grad_evals((size_t)n_chains, 0);
  double setup_s = 0.0;
  const bool want_values = values != nullptr || o.compute_values != 0;
  std::vector<stanli_sample_report> tmp_reports((size_t)n_chains);
  if (reports != nullptr) {
    for (int c = 0; c < n_chains; ++c)
      stanli_sample_report_init(&tmp_reports[(size_t)c]);
  }
  const int rc = sample_multi_impl(
      m, &o, &mo, &ao, o.refresh, want_values, o.log_messages != 0, draws,
      stats, values, cb.draw, cb.draw_user, cb.progress, cb.progress_user,
      cb.poll, cb.poll_user, cb.interrupted,
      reports != nullptr ? tmp_reports.data() : nullptr,
      reports != nullptr ? grad_evals.data() : nullptr,
      reports != nullptr ? &setup_s : nullptr, o.allow_relaxed != 0, err,
      err_len);
  if (reports != nullptr && rc >= 0) {
    auto* base = reinterpret_cast<unsigned char*>(reports);
    for (int c = 0; c < n_chains; ++c) {
      tmp_reports[(size_t)c].struct_size = report_stride;
      tmp_reports[(size_t)c].n_grad_evals = grad_evals[(size_t)c];
      tmp_reports[(size_t)c].setup_seconds = setup_s;
      std::memcpy(base + (size_t)c * report_stride, &tmp_reports[(size_t)c],
                  report_stride);
    }
  }
  return rc;
}

int stanli_summary_stats(const double* draws, int64_t n_chains, int64_t n_draws,
                         int64_t n_cols, double* out) {
  if (n_chains < 0 || n_draws < 0 || n_cols < 0) return 1;
  if (n_cols > 0 && out == nullptr) return 1;
  if (n_chains > 0 && n_draws > 0 && n_cols > 0 && draws == nullptr) return 1;
  return guarded(nullptr, 0, 1, [&] {
    stanli::DrawSet d{draws, n_chains, n_draws, n_cols};
    const auto s = stanli::summarize(d, {});
    for (size_t j = 0; j < s.size(); ++j) {
      double* r = out + (int64_t)j * STANLI_N_SUMMARY_STATS;
      r[STANLI_STAT_MEAN] = s[j].mean;
      r[STANLI_STAT_MCSE_MEAN] = s[j].mcse_mean;
      r[STANLI_STAT_SD] = s[j].sd;
      r[STANLI_STAT_MCSE_SD] = s[j].mcse_sd;
      r[STANLI_STAT_Q5] = s[j].q5;
      r[STANLI_STAT_Q50] = s[j].q50;
      r[STANLI_STAT_Q95] = s[j].q95;
      r[STANLI_STAT_ESS_BULK] = s[j].ess_bulk;
      r[STANLI_STAT_ESS_TAIL] = s[j].ess_tail;
      r[STANLI_STAT_RHAT] = s[j].rhat;
    }
    return 0;
  });
}

int64_t stanli_sampling_warnings(const stanli_sample_opts* opts,
                                 const stanli_sample_report* reports,
                                 const double* stats, char* out,
                                 size_t out_len) {
  return guarded(nullptr, 0, int64_t{0}, [&]() -> int64_t {
    if (opts == nullptr || reports == nullptr || stats == nullptr) return 0;
    const int64_t n_chains = opts->chains > 0 ? opts->chains : 1;
    size_t report_stride = 0;
    if (!check_report_size(reports, (size_t)n_chains, &report_stride,
                           "stanli_sample_report", nullptr, 0))
      return 0;
    const auto* report_base = reinterpret_cast<const unsigned char*>(reports);
    const int64_t n_stored = stanli_n_stored_draws(opts);
    const int64_t thin = opts->thin > 0 ? (int64_t)opts->thin : 1;
    const int64_t warmup = opts->warmup > 0 ? (int64_t)opts->warmup : 0;
    const int64_t first =
        opts->save_warmup ? (warmup <= 0 ? 0 : (warmup - 1) / thin + 1) : 0;
    const int64_t kept_samples = n_stored - first;
    std::vector<stanli::ChainProblems> chains((size_t)n_chains);
    for (int64_t c = 0; c < n_chains; ++c) {
      stanli_sample_report rep{};
      std::memcpy(&rep, report_base + (size_t)c * report_stride, report_stride);
      auto& p = chains[(size_t)c];
      p.n_divergent = rep.n_divergent;
      p.n_max_treedepth = rep.n_max_treedepth;
      p.ebfmi =
          stanli::ebfmi(stats + (c * n_stored + first) * STANLI_N_SAMPLER_COLS +
                            stanli::COL_ENERGY,
                        kept_samples, STANLI_N_SAMPLER_COLS);
    }
    const std::string text = stanli::format_sampling_warnings(
        chains, opts->samples, opts->max_depth > 0 ? opts->max_depth : 10);
    if (out != nullptr && out_len > 0) {
      const size_t k = std::min(text.size(), out_len - 1);
      std::memcpy(out, text.data(), k);
      out[k] = '\0';
    }
    return (int64_t)text.size() + 1;
  });
}

int64_t stanli_diagnose_report(const double* draws, int64_t n_chains,
                               int64_t n_draws, int64_t n_cols,
                               const char* const* names, const double* stats,
                               int max_depth, int* n_failed, int* n_unavailable,
                               char* out, size_t out_len) {
  if (n_chains < 0 || n_draws < 0 || n_cols < 0) return 0;
  if (n_chains > 0 && n_draws > 0 && n_cols > 0 && draws == nullptr) return 0;
  return guarded(nullptr, 0, int64_t{0}, [&]() -> int64_t {
    stanli::DrawSet d{draws, n_chains, n_draws, n_cols};
    const auto report = stanli::diagnostic_report(
        stanli::diagnose_draws(d, names, stats, max_depth));
    if (n_failed != nullptr) *n_failed = report.failed;
    if (n_unavailable != nullptr) *n_unavailable = report.unavailable;
    if (out != nullptr && out_len > 0) {
      const size_t k = std::min(report.text.size(), out_len - 1);
      std::memcpy(out, report.text.data(), k);
      out[k] = '\0';
    }
    return (int64_t)report.text.size() + 1;
  });
}

namespace {
// The L-BFGS controls optimize and Pathfinder share.
void lbfgs_rules(Rules& r, double init_alpha, double tol_obj,
                 double tol_rel_obj, double tol_grad, double tol_rel_grad,
                 double tol_param, int history_size) {
  r.positive("init_alpha", init_alpha);
  r.positive("tol_obj", tol_obj);
  r.positive("tol_rel_obj", tol_rel_obj);
  r.positive("tol_grad", tol_grad);
  r.positive("tol_rel_grad", tol_rel_grad);
  r.positive("tol_param", tol_param);
  r.at_least("history_size", history_size, 1);
}

int null_options(char* err, size_t err_len) {
  put_err(err, err_len, "null options");
  return 1;
}
}  // namespace

int stanli_optimize_opts_check(const stanli_optimize_opts* o, char* err,
                               size_t err_len) {
  if (o == nullptr) return null_options(err, err_len);
  Rules r;
  r.chain_ids(o->chain_id, 1);
  r.at_least("iter", o->iter, 1);
  lbfgs_rules(r, o->init_alpha, o->tol_obj, o->tol_rel_obj, o->tol_grad,
              o->tol_rel_grad, o->tol_param, o->history_size);
  r.init_radius(o->init_radius);
  return r.report(err, err_len);
}

int stanli_fixed_param_opts_check(const stanli_fixed_param_opts* o, char* err,
                                  size_t err_len) {
  if (o == nullptr) return null_options(err, err_len);
  Rules r;
  r.at_least("chains", o->chains, 1);
  r.chain_ids(o->chain_id, o->chains);
  r.at_least("samples", o->samples, 0);
  r.at_least("thin", o->thin, 1);
  r.init_radius(o->init_radius);
  r.at_least("refresh", o->refresh, 0);
  return r.report(err, err_len);
}

int stanli_laplace_opts_check(const stanli_laplace_opts* o, char* err,
                              size_t err_len) {
  if (o == nullptr) return null_options(err, err_len);
  Rules r;
  r.at_least("draws", o->draws, 1);
  r.at_least("refresh", o->refresh, 0);
  return r.report(err, err_len);
}

int stanli_pathfinder_opts_check(const stanli_pathfinder_opts* o, char* err,
                                 size_t err_len) {
  if (o == nullptr) return null_options(err, err_len);
  Rules r;
  r.chain_ids(o->chain_id, 1);
  r.at_least("num_paths", o->num_paths, 1);
  r.at_least("num_draws", o->num_draws, 1);
  r.at_least("num_elbo_draws", o->num_elbo_draws, 1);
  r.at_least("max_lbfgs_iters", o->max_lbfgs_iters, 1);
  lbfgs_rules(r, o->init_alpha, o->tol_obj, o->tol_rel_obj, o->tol_grad,
              o->tol_rel_grad, o->tol_param, o->history_size);
  r.init_radius(o->init_radius);
  r.at_least("refresh", o->refresh, 0);
  return r.report(err, err_len);
}

int stanli_variational_opts_check(const stanli_variational_opts* o, char* err,
                                  size_t err_len) {
  if (o == nullptr) return null_options(err, err_len);
  Rules r;
  r.chain_ids(o->chain_id, 1);
  r.require(o->algorithm == STANLI_ADVI_MEANFIELD ||
                o->algorithm == STANLI_ADVI_FULLRANK,
            "algorithm must be STANLI_ADVI_MEANFIELD or STANLI_ADVI_FULLRANK");
  r.at_least("iter", o->iter, 1);
  r.at_least("grad_samples", o->grad_samples, 1);
  r.at_least("elbo_samples", o->elbo_samples, 1);
  r.positive("eta", o->eta);
  r.at_least("adapt_iter", o->adapt_iter, 1);
  r.positive("tol_rel_obj", o->tol_rel_obj);
  r.at_least("eval_elbo", o->eval_elbo, 1);
  r.at_least("output_samples", o->output_samples, 1);
  r.init_radius(o->init_radius);
  return r.report(err, err_len);
}

void stanli_optimize_opts_init(stanli_optimize_opts* o) {
  if (o == nullptr) return;
  *o = stanli_optimize_opts{};
  o->struct_size = sizeof(stanli_optimize_opts);
  const stanli::OptimizeConfig d;
  o->seed = d.seed;
  o->chain_id = d.chain_id;
  o->iter = d.iter;
  o->jacobian = d.jacobian ? 1 : 0;
  o->init_alpha = d.init_alpha;
  o->tol_obj = d.tol_obj;
  o->tol_rel_obj = d.tol_rel_obj;
  o->tol_grad = d.tol_grad;
  o->tol_rel_grad = d.tol_rel_grad;
  o->tol_param = d.tol_param;
  o->history_size = d.history_size;
  o->init_radius = d.init_radius;
  o->init = nullptr;
}

int stanli_optimize(stanli_model* m, const stanli_optimize_opts* opts,
                    double* unconstrained, double* values, double* lp,
                    const stanli_run_callbacks* callbacks, char* err,
                    size_t err_len) {
  if (opts == nullptr) {
    put_err(err, err_len, "null options");
    return 1;
  }
  stanli_optimize_opts o;
  stanli_run_callbacks cb;
  if (!read_sized_opts(opts, &o, stanli_optimize_opts_init,
                       "stanli_optimize_opts", err, err_len) ||
      !read_callbacks(callbacks, &cb, err, err_len))
    return 1;
  return guarded_interruptible(err, err_len, 1, cb.interrupted, [&] {
    if (m == nullptr) throw std::invalid_argument("null model");
    if (m->ex->n_params() > 0 && unconstrained == nullptr)
      throw std::invalid_argument("null unconstrained output buffer");
    if (stanli_optimize_opts_check(&o, err, err_len) != 0) return 1;
    stanli::OptimizeConfig cfg;
    cfg.seed = o.seed;
    cfg.chain_id = o.chain_id;
    cfg.iter = o.iter;
    cfg.jacobian = o.jacobian != 0;
    cfg.init_alpha = o.init_alpha;
    cfg.tol_obj = o.tol_obj;
    cfg.tol_rel_obj = o.tol_rel_obj;
    cfg.tol_grad = o.tol_grad;
    cfg.tol_rel_grad = o.tol_rel_grad;
    cfg.tol_param = o.tol_param;
    cfg.history_size = o.history_size;
    cfg.init_radius = o.init_radius;
    cfg.init = o.init;

    const stanli::AlgorithmHost host =
        algorithm_host(m, nullptr, nullptr, cb.poll, cb.poll_user);
    const stanli::OptimizeResult r =
        stanli::run_optimize(m->executor(cfg.jacobian), host, cfg);
    if (r.interrupted) {
      if (cb.interrupted != nullptr) *cb.interrupted = 1;
      return 0;
    }
    for (size_t i = 0; i < r.unconstrained.size(); ++i)
      unconstrained[i] = r.unconstrained[i];
    if (values != nullptr)
      for (size_t i = 0; i < r.values.size(); ++i) values[i] = r.values[i];
    if (lp != nullptr) *lp = r.lp;
    if (r.return_code != 0)
      put_err(
          err, err_len,
          r.message.empty() ? "L-BFGS did not converge" : r.message.c_str());
    return r.return_code;
  });
}

void stanli_fixed_param_opts_init(stanli_fixed_param_opts* o) {
  if (o == nullptr) return;
  *o = stanli_fixed_param_opts{};
  o->struct_size = sizeof(stanli_fixed_param_opts);
  const stanli::FixedParamConfig d;
  o->seed = d.seed;
  o->chains = 4;
  o->chain_id = d.chain_id;
  o->samples = d.samples;
  o->thin = d.thin;
  o->init_radius = d.init_radius;
  o->inits = nullptr;
  o->refresh = d.refresh;
}

int64_t stanli_fixed_param_n_draws(const stanli_fixed_param_opts* o) {
  if (o == nullptr || o->samples <= 0) return 0;
  const int64_t thin = o->thin > 0 ? (int64_t)o->thin : 1;
  return ((int64_t)o->samples - 1) / thin + 1;
}

int stanli_fixed_param(stanli_model* m, const stanli_fixed_param_opts* opts,
                       double* values, double* seconds,
                       const stanli_run_callbacks* callbacks, char* err,
                       size_t err_len) {
  if (opts == nullptr) {
    put_err(err, err_len, "null options");
    return 1;
  }
  stanli_fixed_param_opts o;
  stanli_run_callbacks cb;
  if (!read_sized_opts(opts, &o, stanli_fixed_param_opts_init,
                       "stanli_fixed_param_opts", err, err_len) ||
      !read_callbacks(callbacks, &cb, err, err_len))
    return 1;
  return guarded_interruptible(err, err_len, 1, cb.interrupted, [&] {
    if (m == nullptr) throw std::invalid_argument("null model");
    if (stanli_fixed_param_opts_check(&o, err, err_len) != 0) return 1;
    const stanli::AlgorithmHost host =
        algorithm_host(m, cb.log, cb.log_user, cb.poll, cb.poll_user);
    const int64_t n = m->ex->n_params();
    const int64_t rows = stanli_fixed_param_n_draws(&o);
    const int64_t width = row_width(*m);
    stanli::FixedParamConfig cfg;
    cfg.seed = o.seed;
    cfg.samples = o.samples;
    cfg.thin = o.thin;
    cfg.init_radius = o.init_radius;
    cfg.refresh = o.refresh;
    for (int c = 0; c < o.chains; ++c) {
      cfg.chain_id = o.chain_id + c;
      cfg.init = o.inits ? o.inits + (int64_t)c * n : nullptr;
      const auto started = std::chrono::steady_clock::now();
      const stanli::AlgorithmResult r =
          stanli::run_fixed_param(*m->ex, host, cfg);
      if (seconds != nullptr)
        seconds[c] = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - started)
                         .count();
      if (r.interrupted || r.return_code != 0) {
        const std::string what =
            "chain " + std::to_string(cfg.chain_id) + ": " +
            (r.message.empty() ? "fixed_param failed" : r.message);
        stanli::AlgorithmResult failed = r;
        failed.message = what;
        return algorithm_status(failed, cb.interrupted, err, err_len,
                                what.c_str());
      }
      if (r.rows() != rows || r.n_columns != width)
        throw std::runtime_error("fixed_param wrote " +
                                 std::to_string(r.rows()) + " rows, expected " +
                                 std::to_string(rows));
      if (values != nullptr && rows > 0 && width > 0) {
        const size_t stride =
            static_cast<size_t>(rows) * static_cast<size_t>(width);
        std::memcpy(values + static_cast<size_t>(c) * stride, r.values.data(),
                    sizeof(double) * stride);
      }
    }
    return 0;
  });
}

void stanli_laplace_opts_init(stanli_laplace_opts* o) {
  if (o == nullptr) return;
  *o = stanli_laplace_opts{};
  o->struct_size = sizeof(stanli_laplace_opts);
  const stanli::LaplaceConfig d;
  o->seed = d.seed;
  o->draws = d.draws;
  o->jacobian = d.jacobian ? 1 : 0;
  o->calculate_lp = d.calculate_lp ? 1 : 0;
  o->refresh = d.refresh;
}

int stanli_laplace_sample(stanli_model* m, const stanli_laplace_opts* opts,
                          const double* mode, double* values, double* lp,
                          double* lp_approx,
                          const stanli_run_callbacks* callbacks, char* err,
                          size_t err_len) {
  if (opts == nullptr) {
    put_err(err, err_len, "null options");
    return 1;
  }
  stanli_laplace_opts o;
  stanli_run_callbacks cb;
  if (!read_sized_opts(opts, &o, stanli_laplace_opts_init,
                       "stanli_laplace_opts", err, err_len) ||
      !read_callbacks(callbacks, &cb, err, err_len))
    return 1;
  return guarded_interruptible(err, err_len, 1, cb.interrupted, [&] {
    if (m == nullptr) throw std::invalid_argument("null model");
    if (m->ex->n_params() > 0 && mode == nullptr)
      throw std::invalid_argument("null mode buffer");
    if (stanli_laplace_opts_check(&o, err, err_len) != 0) return 1;
    const stanli::AlgorithmHost host =
        algorithm_host(m, cb.log, cb.log_user, cb.poll, cb.poll_user);
    stanli::LaplaceConfig cfg;
    cfg.seed = o.seed;
    cfg.draws = o.draws;
    cfg.jacobian = o.jacobian != 0;
    cfg.calculate_lp = o.calculate_lp != 0;
    cfg.refresh = o.refresh;
    const stanli::AlgorithmResult r =
        stanli::run_laplace(m->executor(cfg.jacobian), host, mode, cfg);
    const int rc =
        algorithm_status(r, cb.interrupted, err, err_len, "laplace failed");
    if (rc != 0 || r.interrupted) return rc;
    if (r.rows() != cfg.draws)
      throw std::runtime_error("laplace wrote " + std::to_string(r.rows()) +
                               " rows, expected " + std::to_string(cfg.draws));
    copy_out(values, r.values);
    copy_out(lp, r.lp);
    copy_out(lp_approx, r.lp_approx);
    return 0;
  });
}

void stanli_pathfinder_opts_init(stanli_pathfinder_opts* o) {
  if (o == nullptr) return;
  *o = stanli_pathfinder_opts{};
  o->struct_size = sizeof(stanli_pathfinder_opts);
  const stanli::PathfinderRunConfig d;
  o->seed = d.seed;
  o->chain_id = d.chain_id;
  o->num_paths = d.num_paths;
  o->num_draws = d.num_draws;
  o->num_psis_draws = d.num_psis_draws;
  o->num_elbo_draws = d.num_elbo_draws;
  o->max_lbfgs_iters = d.max_lbfgs_iters;
  o->history_size = d.history_size;
  o->init_alpha = d.init_alpha;
  o->tol_obj = d.tol_obj;
  o->tol_rel_obj = d.tol_rel_obj;
  o->tol_grad = d.tol_grad;
  o->tol_rel_grad = d.tol_rel_grad;
  o->tol_param = d.tol_param;
  o->init_radius = d.init_radius;
  o->inits = nullptr;
  o->psis_resample = d.psis_resample ? 1 : 0;
  o->calculate_lp = d.calculate_lp ? 1 : 0;
  o->refresh = d.refresh;
}

int64_t stanli_pathfinder_max_draws(const stanli_pathfinder_opts* o) {
  return o == nullptr ? 0 : stanli::pathfinder_max_draws(pathfinder_config(*o));
}

int stanli_pathfinder(stanli_model* m, const stanli_pathfinder_opts* opts,
                      double* values, double* lp, double* lp_approx,
                      double* path, int64_t* n_draws,
                      const stanli_run_callbacks* callbacks, char* err,
                      size_t err_len) {
  if (opts == nullptr) {
    put_err(err, err_len, "null options");
    return 1;
  }
  stanli_pathfinder_opts o;
  stanli_run_callbacks cb;
  if (!read_sized_opts(opts, &o, stanli_pathfinder_opts_init,
                       "stanli_pathfinder_opts", err, err_len) ||
      !read_callbacks(callbacks, &cb, err, err_len))
    return 1;
  return guarded_interruptible(err, err_len, 1, cb.interrupted, [&] {
    if (n_draws != nullptr) *n_draws = 0;
    if (m == nullptr) throw std::invalid_argument("null model");
    if (stanli_pathfinder_opts_check(&o, err, err_len) != 0) return 1;
    const stanli::AlgorithmHost host =
        algorithm_host(m, cb.log, cb.log_user, cb.poll, cb.poll_user);
    const stanli::PathfinderRunConfig cfg = pathfinder_config(o);
    const stanli::AlgorithmResult r =
        stanli::run_pathfinder_paths(*m->ex, host, cfg);
    const int rc =
        algorithm_status(r, cb.interrupted, err, err_len, "pathfinder failed");
    if (rc != 0 || r.interrupted) return rc;
    if (r.rows() > stanli::pathfinder_max_draws(cfg))
      throw std::runtime_error("pathfinder wrote more rows than it may");
    copy_out(values, r.values);
    copy_out(lp, r.lp);
    copy_out(lp_approx, r.lp_approx);
    copy_out(path, r.path);
    if (n_draws != nullptr) *n_draws = r.rows();
    return 0;
  });
}

void stanli_variational_opts_init(stanli_variational_opts* o) {
  if (o == nullptr) return;
  *o = stanli_variational_opts{};
  o->struct_size = sizeof(stanli_variational_opts);
  const stanli::VariationalConfig d;
  o->seed = d.seed;
  o->chain_id = d.chain_id;
  o->algorithm = d.fullrank ? STANLI_ADVI_FULLRANK : STANLI_ADVI_MEANFIELD;
  o->iter = d.iter;
  o->grad_samples = d.grad_samples;
  o->elbo_samples = d.elbo_samples;
  o->eta = d.eta;
  o->adapt_engaged = d.adapt_engaged ? 1 : 0;
  o->adapt_iter = d.adapt_iter;
  o->tol_rel_obj = d.tol_rel_obj;
  o->eval_elbo = d.eval_elbo;
  o->output_samples = d.output_samples;
  o->init_radius = d.init_radius;
  o->init = nullptr;
}

int stanli_variational(stanli_model* m, const stanli_variational_opts* opts,
                       double* mean, double* values, double* lp,
                       double* lp_approx, const stanli_run_callbacks* callbacks,
                       char* err, size_t err_len) {
  if (opts == nullptr) {
    put_err(err, err_len, "null options");
    return 1;
  }
  stanli_variational_opts o;
  stanli_run_callbacks cb;
  if (!read_sized_opts(opts, &o, stanli_variational_opts_init,
                       "stanli_variational_opts", err, err_len) ||
      !read_callbacks(callbacks, &cb, err, err_len))
    return 1;
  return guarded_interruptible(err, err_len, 1, cb.interrupted, [&] {
    if (m == nullptr) throw std::invalid_argument("null model");
    if (stanli_variational_opts_check(&o, err, err_len) != 0) return 1;
    const stanli::AlgorithmHost host =
        algorithm_host(m, cb.log, cb.log_user, cb.poll, cb.poll_user);
    stanli::VariationalConfig cfg;
    cfg.seed = o.seed;
    cfg.chain_id = o.chain_id;
    cfg.fullrank = o.algorithm == STANLI_ADVI_FULLRANK;
    cfg.iter = o.iter;
    cfg.grad_samples = o.grad_samples;
    cfg.elbo_samples = o.elbo_samples;
    cfg.eta = o.eta;
    cfg.adapt_engaged = o.adapt_engaged != 0;
    cfg.adapt_iter = o.adapt_iter;
    cfg.tol_rel_obj = o.tol_rel_obj;
    cfg.eval_elbo = o.eval_elbo;
    cfg.output_samples = o.output_samples;
    cfg.init_radius = o.init_radius;
    cfg.init = o.init;
    const stanli::AlgorithmResult r =
        stanli::run_variational(*m->ex, host, cfg);
    const int rc =
        algorithm_status(r, cb.interrupted, err, err_len, "variational failed");
    if (rc != 0 || r.interrupted) return rc;
    if (r.rows() != cfg.output_samples)
      throw std::runtime_error("variational wrote " + std::to_string(r.rows()) +
                               " rows, expected " +
                               std::to_string(cfg.output_samples));
    copy_out(mean, r.mean);
    copy_out(values, r.values);
    copy_out(lp, r.lp);
    copy_out(lp_approx, r.lp_approx);
    return 0;
  });
}

int64_t stanli_n_constrained(const stanli_model* m) {
  return m == nullptr ? 0 : m->n_con;
}

const char* stanli_constrained_name(const stanli_model* m, int64_t i) {
  if (m == nullptr || i < 0 || i >= (int64_t)m->flat_names.size())
    return nullptr;
  return m->flat_names[i].c_str();
}

int64_t stanli_n_param_blocks(const stanli_model* m) {
  return m == nullptr || m->whiten ? 0 : (int64_t)m->cm.unc_params.size();
}

const char* stanli_param_block_name(const stanli_model* m, int64_t i) {
  if (m == nullptr || m->whiten || i < 0 ||
      i >= (int64_t)m->cm.unc_params.size())
    return nullptr;
  return m->cm.unc_params[(size_t)i].name.c_str();
}

int64_t stanli_param_block_size(const stanli_model* m, int64_t i) {
  if (m == nullptr || m->whiten || i < 0 ||
      i >= (int64_t)m->cm.unc_params.size())
    return -1;
  return m->cm.unc_params[(size_t)i].len;
}

int64_t stanli_wa_n_columns(const stanli_model* m) {
  return m == nullptr ? 0 : m->wa_n;
}

int64_t stanli_n_output_columns(const stanli_model* m) {
  return m == nullptr ? 0 : row_width(*m);
}

const char* stanli_output_column_name(const stanli_model* m, int64_t i) {
  if (m == nullptr) return nullptr;
  const std::vector<std::string>& names = row_names(*m);
  if (i < 0 || i >= (int64_t)names.size()) return nullptr;
  return names[(size_t)i].c_str();
}

int64_t stanli_model_n_compiler_messages(const stanli_model* m) {
  return m == nullptr ? 0 : (int64_t)m->compiler_messages.size();
}

stanli_compiler_message_kind stanli_model_compiler_message_kind(
    const stanli_model* m, int64_t i) {
  if (m == nullptr || i < 0 || i >= (int64_t)m->compiler_messages.size())
    return STANLI_COMPILER_MESSAGE_NONE;
  return m->compiler_messages[(size_t)i].kind;
}

const char* stanli_model_compiler_message(const stanli_model* m, int64_t i) {
  if (m == nullptr || i < 0 || i >= (int64_t)m->compiler_messages.size())
    return nullptr;
  return m->compiler_messages[(size_t)i].text.c_str();
}

namespace {
const std::vector<Variable>* variable_set(const stanli_model* m, int set) {
  if (m == nullptr) return nullptr;
  if (set == STANLI_CONSTRAINED_COLUMNS) return &m->con_vars;
  if (set == STANLI_WRITE_ARRAY_COLUMNS) return &m->wa_vars;
  if (set == STANLI_OUTPUT_COLUMNS)
    return m->wa_n > 0 ? &m->wa_vars : &m->con_vars;
  return nullptr;
}

const Variable* variable_at(const stanli_model* m, int set, int64_t i) {
  const std::vector<Variable>* vars = variable_set(m, set);
  if (vars == nullptr || i < 0 || i >= (int64_t)vars->size()) return nullptr;
  return &(*vars)[(size_t)i];
}
}  // namespace

int64_t stanli_n_variables(const stanli_model* m, int set) {
  const std::vector<Variable>* vars = variable_set(m, set);
  return vars == nullptr ? 0 : (int64_t)vars->size();
}

const char* stanli_variable_name(const stanli_model* m, int set, int64_t i) {
  const Variable* v = variable_at(m, set, i);
  return v == nullptr ? nullptr : v->name.c_str();
}

int64_t stanli_variable_n_dims(const stanli_model* m, int set, int64_t i) {
  const Variable* v = variable_at(m, set, i);
  return v == nullptr ? 0 : (int64_t)v->dims.size();
}

int64_t stanli_variable_dim(const stanli_model* m, int set, int64_t i,
                            int64_t k) {
  const Variable* v = variable_at(m, set, i);
  if (v == nullptr || k < 0 || k >= (int64_t)v->dims.size()) return 0;
  return v->dims[(size_t)k];
}

int64_t stanli_variable_n_annotations(const stanli_model* m, int set,
                                      int64_t i) {
  const Variable* v = variable_at(m, set, i);
  return v == nullptr ? 0 : (int64_t)v->annotations.size();
}

const char* stanli_variable_annotation(const stanli_model* m, int set,
                                       int64_t i, int64_t k) {
  const Variable* v = variable_at(m, set, i);
  if (v == nullptr || k < 0 || k >= (int64_t)v->annotations.size())
    return nullptr;
  return v->annotations[(size_t)k].c_str();
}

#define STANLI_FIELD(T, f) \
  {#T, #f, offsetof(T, f), sizeof(((T*)nullptr)->f), sizeof(T)}

namespace {
const stanli_field_layout kFieldLayouts[] = {
    STANLI_FIELD(stanli_model_opts, struct_size),
    STANLI_FIELD(stanli_model_opts, seed),
    STANLI_FIELD(stanli_model_opts, threads_per_chain),
    STANLI_FIELD(stanli_model_opts, execution_report),
    STANLI_FIELD(stanli_model_opts, parallel_write_array),
    STANLI_FIELD(stanli_model_opts, parallel_blas),
    STANLI_FIELD(stanli_run_callbacks, struct_size),
    STANLI_FIELD(stanli_run_callbacks, poll),
    STANLI_FIELD(stanli_run_callbacks, poll_user),
    STANLI_FIELD(stanli_run_callbacks, progress),
    STANLI_FIELD(stanli_run_callbacks, progress_user),
    STANLI_FIELD(stanli_run_callbacks, log),
    STANLI_FIELD(stanli_run_callbacks, log_user),
    STANLI_FIELD(stanli_run_callbacks, draw),
    STANLI_FIELD(stanli_run_callbacks, draw_user),
    STANLI_FIELD(stanli_run_callbacks, step),
    STANLI_FIELD(stanli_run_callbacks, step_user),
    STANLI_FIELD(stanli_run_callbacks, path),
    STANLI_FIELD(stanli_run_callbacks, path_user),
    STANLI_FIELD(stanli_run_callbacks, interrupted),
    STANLI_FIELD(stanli_sample_opts, struct_size),
    STANLI_FIELD(stanli_sample_opts, seed),
    STANLI_FIELD(stanli_sample_opts, chains),
    STANLI_FIELD(stanli_sample_opts, chain_id),
    STANLI_FIELD(stanli_sample_opts, warmup),
    STANLI_FIELD(stanli_sample_opts, samples),
    STANLI_FIELD(stanli_sample_opts, thin),
    STANLI_FIELD(stanli_sample_opts, delta),
    STANLI_FIELD(stanli_sample_opts, max_depth),
    STANLI_FIELD(stanli_sample_opts, save_warmup),
    STANLI_FIELD(stanli_sample_opts, init_radius),
    STANLI_FIELD(stanli_sample_opts, inits),
    STANLI_FIELD(stanli_sample_opts, num_threads),
    STANLI_FIELD(stanli_sample_opts, resume_in),
    STANLI_FIELD(stanli_sample_opts, resume_in_len),
    STANLI_FIELD(stanli_sample_opts, resume_out),
    STANLI_FIELD(stanli_sample_opts, refresh),
    STANLI_FIELD(stanli_sample_opts, compute_values),
    STANLI_FIELD(stanli_sample_opts, log_messages),
    STANLI_FIELD(stanli_sample_opts, allow_relaxed),
    STANLI_FIELD(stanli_sample_report, struct_size),
    STANLI_FIELD(stanli_sample_report, warmup_seconds),
    STANLI_FIELD(stanli_sample_report, sampling_seconds),
    STANLI_FIELD(stanli_sample_report, n_divergent),
    STANLI_FIELD(stanli_sample_report, n_max_treedepth),
    STANLI_FIELD(stanli_sample_report, n_grad_evals),
    STANLI_FIELD(stanli_sample_report, setup_seconds),
    STANLI_FIELD(stanli_metric_opts, struct_size),
    STANLI_FIELD(stanli_metric_opts, metric),
    STANLI_FIELD(stanli_metric_opts, inv_metric),
    STANLI_FIELD(stanli_metric_opts, step_size),
    STANLI_FIELD(stanli_metric_opts, adapt_engaged),
    STANLI_FIELD(stanli_metric_opts, adapt_metric),
    STANLI_FIELD(stanli_metric_opts, adapted_step_size),
    STANLI_FIELD(stanli_metric_opts, adapted_inv_metric),
    STANLI_FIELD(stanli_adapt_opts, struct_size),
    STANLI_FIELD(stanli_adapt_opts, gamma),
    STANLI_FIELD(stanli_adapt_opts, kappa),
    STANLI_FIELD(stanli_adapt_opts, t0),
    STANLI_FIELD(stanli_adapt_opts, init_buffer),
    STANLI_FIELD(stanli_adapt_opts, term_buffer),
    STANLI_FIELD(stanli_adapt_opts, window),
    STANLI_FIELD(stanli_adapt_opts, stepsize_jitter),
    STANLI_FIELD(stanli_model_threading_info, struct_size),
    STANLI_FIELD(stanli_model_threading_info, threads_per_chain),
    STANLI_FIELD(stanli_model_threading_info, threads_auto),
    STANLI_FIELD(stanli_model_threading_info, reduce_sum_count),
    STANLI_FIELD(stanli_model_threading_info, row_chunk_count),
    STANLI_FIELD(stanli_model_threading_info, parfor_count),
    STANLI_FIELD(stanli_model_threading_info, stan_num_threads_pinned),
    STANLI_FIELD(stanli_model_threading_info, reduce_sum_notice),
    STANLI_FIELD(stanli_optimize_opts, struct_size),
    STANLI_FIELD(stanli_optimize_opts, seed),
    STANLI_FIELD(stanli_optimize_opts, chain_id),
    STANLI_FIELD(stanli_optimize_opts, iter),
    STANLI_FIELD(stanli_optimize_opts, jacobian),
    STANLI_FIELD(stanli_optimize_opts, init_alpha),
    STANLI_FIELD(stanli_optimize_opts, tol_obj),
    STANLI_FIELD(stanli_optimize_opts, tol_rel_obj),
    STANLI_FIELD(stanli_optimize_opts, tol_grad),
    STANLI_FIELD(stanli_optimize_opts, tol_rel_grad),
    STANLI_FIELD(stanli_optimize_opts, tol_param),
    STANLI_FIELD(stanli_optimize_opts, history_size),
    STANLI_FIELD(stanli_optimize_opts, init_radius),
    STANLI_FIELD(stanli_optimize_opts, init),
    STANLI_FIELD(stanli_walnuts_opts, struct_size),
    STANLI_FIELD(stanli_walnuts_opts, seed),
    STANLI_FIELD(stanli_walnuts_opts, chain_id),
    STANLI_FIELD(stanli_walnuts_opts, warmup),
    STANLI_FIELD(stanli_walnuts_opts, samples),
    STANLI_FIELD(stanli_walnuts_opts, max_error),
    STANLI_FIELD(stanli_walnuts_opts, init_radius),
    STANLI_FIELD(stanli_walnuts_opts, init),
    STANLI_FIELD(stanli_fixed_param_opts, struct_size),
    STANLI_FIELD(stanli_fixed_param_opts, seed),
    STANLI_FIELD(stanli_fixed_param_opts, chains),
    STANLI_FIELD(stanli_fixed_param_opts, chain_id),
    STANLI_FIELD(stanli_fixed_param_opts, samples),
    STANLI_FIELD(stanli_fixed_param_opts, thin),
    STANLI_FIELD(stanli_fixed_param_opts, init_radius),
    STANLI_FIELD(stanli_fixed_param_opts, inits),
    STANLI_FIELD(stanli_fixed_param_opts, refresh),
    STANLI_FIELD(stanli_laplace_opts, struct_size),
    STANLI_FIELD(stanli_laplace_opts, seed),
    STANLI_FIELD(stanli_laplace_opts, draws),
    STANLI_FIELD(stanli_laplace_opts, jacobian),
    STANLI_FIELD(stanli_laplace_opts, calculate_lp),
    STANLI_FIELD(stanli_laplace_opts, refresh),
    STANLI_FIELD(stanli_pathfinder_opts, struct_size),
    STANLI_FIELD(stanli_pathfinder_opts, seed),
    STANLI_FIELD(stanli_pathfinder_opts, chain_id),
    STANLI_FIELD(stanli_pathfinder_opts, num_paths),
    STANLI_FIELD(stanli_pathfinder_opts, num_draws),
    STANLI_FIELD(stanli_pathfinder_opts, num_psis_draws),
    STANLI_FIELD(stanli_pathfinder_opts, num_elbo_draws),
    STANLI_FIELD(stanli_pathfinder_opts, max_lbfgs_iters),
    STANLI_FIELD(stanli_pathfinder_opts, history_size),
    STANLI_FIELD(stanli_pathfinder_opts, init_alpha),
    STANLI_FIELD(stanli_pathfinder_opts, tol_obj),
    STANLI_FIELD(stanli_pathfinder_opts, tol_rel_obj),
    STANLI_FIELD(stanli_pathfinder_opts, tol_grad),
    STANLI_FIELD(stanli_pathfinder_opts, tol_rel_grad),
    STANLI_FIELD(stanli_pathfinder_opts, tol_param),
    STANLI_FIELD(stanli_pathfinder_opts, init_radius),
    STANLI_FIELD(stanli_pathfinder_opts, inits),
    STANLI_FIELD(stanli_pathfinder_opts, psis_resample),
    STANLI_FIELD(stanli_pathfinder_opts, calculate_lp),
    STANLI_FIELD(stanli_pathfinder_opts, refresh),
    STANLI_FIELD(stanli_variational_opts, struct_size),
    STANLI_FIELD(stanli_variational_opts, seed),
    STANLI_FIELD(stanli_variational_opts, chain_id),
    STANLI_FIELD(stanli_variational_opts, algorithm),
    STANLI_FIELD(stanli_variational_opts, iter),
    STANLI_FIELD(stanli_variational_opts, grad_samples),
    STANLI_FIELD(stanli_variational_opts, elbo_samples),
    STANLI_FIELD(stanli_variational_opts, eta),
    STANLI_FIELD(stanli_variational_opts, adapt_engaged),
    STANLI_FIELD(stanli_variational_opts, adapt_iter),
    STANLI_FIELD(stanli_variational_opts, tol_rel_obj),
    STANLI_FIELD(stanli_variational_opts, eval_elbo),
    STANLI_FIELD(stanli_variational_opts, output_samples),
    STANLI_FIELD(stanli_variational_opts, init_radius),
    STANLI_FIELD(stanli_variational_opts, init),
    STANLI_FIELD(stanli_laplace_whiten_opts, struct_size),
    STANLI_FIELD(stanli_laplace_whiten_opts, seed),
    STANLI_FIELD(stanli_laplace_whiten_opts, max_outer),
    STANLI_FIELD(stanli_laplace_whiten_opts, inner_iter),
    STANLI_FIELD(stanli_laplace_whiten_opts, pattern_tolerance),
    STANLI_FIELD(stanli_laplace_whiten_opts, threshold),
    STANLI_FIELD(stanli_laplace_whiten_opts, repair),
    STANLI_FIELD(stanli_laplace_whiten_opts, clip),
    STANLI_FIELD(stanli_laplace_whiten_opts, dense_pattern),
    STANLI_FIELD(stanli_laplace_whiten_opts, dense_hessian),
    STANLI_FIELD(stanli_laplace_whiten_opts, keep_precision),
    STANLI_FIELD(stanli_pathfinder_init_opts, struct_size),
    STANLI_FIELD(stanli_pathfinder_init_opts, num_iterations),
    STANLI_FIELD(stanli_pathfinder_init_opts, num_elbo_draws),
    STANLI_FIELD(stanli_pathfinder_init_opts, history_size),
    STANLI_FIELD(stanli_pathfinder_init_opts, init_radius),
    STANLI_FIELD(stanli_whitening_report, struct_size),
    STANLI_FIELD(stanli_whitening_report, n),
    STANLI_FIELD(stanli_whitening_report, n_latent),
    STANLI_FIELD(stanli_whitening_report, n_theta),
    STANLI_FIELD(stanli_whitening_report, nnz),
    STANLI_FIELD(stanli_whitening_report, rank),
    STANLI_FIELD(stanli_whitening_report, n_clipped),
    STANLI_FIELD(stanli_whitening_report, has_spectrum),
    STANLI_FIELD(stanli_whitening_report, min_eigenvalue),
    STANLI_FIELD(stanli_whitening_report, max_eigenvalue),
    STANLI_FIELD(stanli_whitening_report, n_colors),
    STANLI_FIELD(stanli_whitening_report, pattern_gradients),
    STANLI_FIELD(stanli_whitening_report, marginal_gradients),
    STANLI_FIELD(stanli_whitening_report, final_gradients),
    STANLI_FIELD(stanli_whitening_report, outer_iterations),
    STANLI_FIELD(stanli_whitening_report, outer_evaluations),
    STANLI_FIELD(stanli_whitening_report, pattern_fallback),
    STANLI_FIELD(stanli_whitening_report, has_precision),
    STANLI_FIELD(stanli_function_argument, name),
    STANLI_FIELD(stanli_function_argument, is_int),
    STANLI_FIELD(stanli_function_argument, reals),
    STANLI_FIELD(stanli_function_argument, ints),
    STANLI_FIELD(stanli_function_argument, size),
    STANLI_FIELD(stanli_function_argument, dims),
    STANLI_FIELD(stanli_function_argument, dim_size),
};
}  // namespace

#undef STANLI_FIELD

int64_t stanli_n_field_layouts(void) {
  return (int64_t)(sizeof kFieldLayouts / sizeof kFieldLayouts[0]);
}

const stanli_field_layout* stanli_field_layouts(void) { return kFieldLayouts; }

int stanli_transformed_data_rng(const stanli_model* m) {
  return m != nullptr && m->cm.transformed_data_draws ? 1 : 0;
}

int stanli_mir_has_transformed_data_rng(const char* mir, char* err,
                                        size_t err_len) {
  return guarded(err, err_len, -1, [&] {
    if (mir == nullptr) throw std::invalid_argument("mir is null");
    const stanli::mir::Program p = stanli::decode_program(mir);
    std::set<const stanli::mir::FunDef*> visited;
    std::vector<const stanli::mir::Stmt*> work;
    work.reserve(p.prepare_data.size());
    for (const stanli::mir::Stmt& s : p.prepare_data) work.push_back(&s);

    const auto enqueue_user_fn = [&](const std::string& name,
                                     const std::string& overload) {
      bool matched = false;
      for (const stanli::mir::FunDef& f : p.fun_defs) {
        if (f.name != name) continue;
        if (!overload.empty() && !f.overload.empty() && f.overload != overload)
          continue;
        matched = true;
        if (visited.insert(&f).second)
          for (const stanli::mir::Stmt& st : f.body) work.push_back(&st);
      }
      if (!matched && !overload.empty()) {
        for (const stanli::mir::FunDef& f : p.fun_defs) {
          if (f.name == name && visited.insert(&f).second)
            for (const stanli::mir::Stmt& st : f.body) work.push_back(&st);
        }
      }
    };

    std::vector<const stanli::mir::Expr*> exprs;
    while (!work.empty()) {
      const stanli::mir::Stmt* s = work.back();
      work.pop_back();
      if (s->kind == stanli::mir::Stmt::NRFunApp) {
        if (s->fn_lib == stanli::mir::Expr::Lib::StanLib &&
            s->fn_suffix == stanli::mir::FnSuffix::Rng)
          return 1;
        if (s->fn_lib == stanli::mir::Expr::Lib::UserDefined)
          enqueue_user_fn(s->fn_name, s->fn_overload);
      }
      stanli::mir::for_each_expr(
          *s, [&](const stanli::mir::Expr& e) { exprs.push_back(&e); });
      while (!exprs.empty()) {
        const stanli::mir::Expr* e = exprs.back();
        exprs.pop_back();
        if (e->kind == stanli::mir::Expr::FunApp) {
          if (e->fn_lib == stanli::mir::Expr::Lib::StanLib &&
              e->fn_suffix == stanli::mir::FnSuffix::Rng)
            return 1;
          if (e->fn_lib == stanli::mir::Expr::Lib::UserDefined)
            enqueue_user_fn(e->name, e->fn_overload);
        }
        for (const stanli::mir::Expr& arg : e->args) exprs.push_back(&arg);
      }
      for (const stanli::mir::Stmt& child : s->body) work.push_back(&child);
    }
    return 0;
  });
}

int64_t stanli_wa_n_generated_start(const stanli_model* m) {
  return m != nullptr && m->wa_n > 0 ? m->wa_gq_start : 0;
}

const char* stanli_wa_column_name(const stanli_model* m, int64_t i) {
  if (m == nullptr || i < 0 || i >= (int64_t)m->wa_names.size()) return nullptr;
  return m->wa_names[(size_t)i].c_str();
}

void stanli_wa_seed(stanli_model* m, uint32_t seed, uint32_t chain) {
  if (m != nullptr) m->wa_rng.seed(seed, chain);
}

int stanli_wa_row(stanli_model* m, const double* q, double* out) {
  if (m == nullptr || !m->wa_ex) return 1;
  if ((m->ex->n_params() > 0 && q == nullptr) ||
      (m->wa_n > 0 && out == nullptr))
    return 1;
  return guarded(nullptr, 0, 1, [&] {
    write_row(*m, *m->ex, m->wa_ex.get(), q, out, m->wa_rng);
    return 0;
  });
}

int stanli_constrain(stanli_model* m, const double* q, double* out) {
  if (m == nullptr) return 1;
  if ((m->ex->n_params() > 0 && q == nullptr) ||
      (m->n_con > 0 && out == nullptr))
    return 1;
  return guarded(nullptr, 0, 1, [&] {
    constrained_row(*m->ex, m->cm, q, out);
    return 0;
  });
}

}  // extern "C"
