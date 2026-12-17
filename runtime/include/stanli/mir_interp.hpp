// The MIR interpreter: one double-only evaluator for every place stanli
// executes MIR directly instead of lowering it to StanLIR.
//
// Lowering runs it over prepare_data statements (transformed data is DataOnly,
// so it reduces to concrete values before any op is emitted) and on data-only
// conditions, size expressions and admission probes inside log_prob. The
// interpreted write_array, standalone Stan functions, and constrained
// initialization use it too.
//
// Values are DataMap::Entry directly (real buffer, int mirror where integer,
// column-major dims; empty = scalar), so lowering reads interpreter results
// with no conversion. Anything unsupported raises CompileError naming the
// construct, never a silent wrong answer.
#ifndef STANLI_MIR_INTERP_HPP
#define STANLI_MIR_INTERP_HPP

#include <stanli/assign_size.hpp>
#include <stanli/data.hpp>
#include <stanli/mir.hpp>
#include <stanli/mir_message.hpp>

#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace stanli {

struct BuiltinMatrixMap;
struct BuiltinSpec;
struct DensitySpec;
struct StdlibDensity;
struct FunctionArgumentShape;
struct RangeSelection;
struct WienerForm;
enum class SelectorSite : uint8_t;
enum GpCov : uint8_t;
class MirInterp;

// Host hooks, all optional. Lowering installs the first three; the interpreted
// write_array installs the last two; other callers install none.
struct MirHooks {
  std::function<const DataMap::Entry*(const std::string&)> data;
  std::function<bool(const std::string&, long*)> int_var;
  std::function<bool(MirInterp&, const mir::Expr&, DataMap::Entry*)> fun;
  std::function<bool(const mir::Stmt&)> stmt;
  std::function<void(const std::string&)> on_var_read;
};

class MirInterp {
 public:
  using Value = DataMap::Entry;

  struct AssignShape {
    AssignLeaf leaf = AssignLeaf::None;
    size_t array_levels = 0;
  };

  MirInterp(const std::map<std::string, const mir::FunDef*>& funs,
            std::string where, MirHooks hooks = {});

  std::map<std::string, Value>& env() { return env_; }

  void set_native_extrema(bool on) { native_extrema_ = on; }
  void set_target_sink(double* sum) { target_sink_ = sum; }
  void set_jacobian_sink(double* sum) { jacobian_sink_ = sum; }
  void set_magnitude_sink(double* sum) { magnitude_sink_ = sum; }

  bool propto_context() const { return propto_ctx_; }
  void set_propto_context(bool on) { propto_ctx_ = on; }
  void refuse_propto_densities() { refuse_propto_ = true; }
  void set_model_types(bool on) { model_types_ = on; }

  void set_declared_dims(const std::string& name, std::vector<int64_t> dims) {
    decl_dims_[name] = std::move(dims);
  }
  void set_parent_env(const std::map<std::string, Value>* parent) {
    parent_ = parent;
  }

  Value* find(const std::string& n);
  const Value* lookup(const std::string& n) const;

  void set_probe(bool on) {
    probe_ = on;
    probe_failed_ = false;
  }
  bool probe_failed() const { return probe_failed_; }
  void clear_probe_failed() const { probe_failed_ = false; }

  long as_int(const mir::Expr& e);

  std::vector<double> call(const mir::FunDef& f,
                           const std::vector<std::vector<double>>& args,
                           const std::vector<std::vector<int>>& int_args,
                           const std::vector<bool>* autodiff = nullptr);

  Value call(const mir::FunDef& f, const std::vector<Value>& args,
             const std::vector<bool>* autodiff = nullptr);

  std::vector<Value> call_values(const mir::FunDef& f,
                                 const std::vector<Value>& args);

  Value eval(const mir::Expr& e);

  void run(const std::vector<mir::Stmt>& body) { (void)exec_all(body); }

  enum class [[nodiscard]] Flow { Next, Return, Break, Continue };

  Flow exec(const mir::Stmt& st);
  Flow exec_all(const std::vector<mir::Stmt>& body);

 private:
  struct CallTypes {
    std::map<std::string, bool> formals;
    bool locals = true;
  };

  void exec_simple(const mir::Stmt& st);
  void assign_whole(const std::string& lhs, Value v);
  FunctionArgumentShape function_argument_shape(const mir::Expr& source,
                                                const Value& value) const;
  FunctionArgumentShape function_argument_shape(
      const mir::Expr& source, bool is_int, const std::vector<int64_t>& dims,
      int64_t storage) const;
  Value density_eval(const mir::Expr& e, const DensitySpec& spec);
  Value stdlib_density_eval(const mir::Expr& e, const StdlibDensity& d,
                            const std::vector<Value>& values);
  std::optional<Value> stdlib_call(const mir::Expr& e);
  Value stdlib_intrinsic_eval(const mir::Expr& e);
  std::vector<Value> invoke(const mir::FunDef& f, std::vector<Value> values,
                            const std::vector<bool>& types);
  Value wiener_packed_eval(const mir::Expr& e, const WienerForm& form);
  Value gp_cross_cov(const mir::Expr& e, GpCov family);
  std::vector<double> run_kernel_call(const mir::Expr& e, uint16_t opcode,
                                      uint8_t variant, std::vector<int> idata,
                                      std::vector<std::vector<double>> inputs,
                                      int64_t out_len);
  Value builtin_kernel_eval(const mir::Expr& e, const BuiltinSpec& spec,
                            std::vector<Value> values);
  Value constructor_eval(const mir::Expr& e, const BuiltinSpec& spec);
  Value paired_reduction_eval(const mir::Expr& e, const BuiltinSpec& spec);
  Value grouped_dot_eval(const mir::Expr& e, const BuiltinSpec& spec);
  Value matrix_op_eval(const mir::Expr& e, const BuiltinSpec& spec,
                       BuiltinMatrixMap* map_out = nullptr);
  std::vector<Value> library_values(const mir::Expr& e);
  bool interpreter_autodiff(const mir::Expr& call) const;
  bool assigns_to_array(const std::string& name) const;
  std::string uni_assign_error(const std::string& name, size_t dim, long index,
                               int64_t extent,
                               const std::string& fallback) const;
  void select_leading_array(const std::string& name, const mir::Expr& index,
                            int64_t extent, const Value& rhs,
                            std::vector<int64_t>& selected,
                            const std::string& raw);
  void check_assign_size(const std::string& name,
                         const std::vector<int64_t>& dst, const Value& v);
  void check_prefix_assign_size(const std::string& name, size_t prefix_len,
                                bool omni, const std::vector<int64_t>& dst,
                                const Value& v);
  bool propto(const mir::Expr& e) const;
  bool autodiff(const mir::Expr& e) const;
  void bind_argument_types(const mir::FunDef& f,
                           const std::vector<bool>* autodiff);
  [[noreturn]] void fail(const std::string& msg,
                         const std::string& raw = "") const;
  [[noreturn]] void reject(MessageError error, const std::string& msg,
                           const std::string& raw = "") const;
  [[noreturn]] void fail_builtin(const std::string& function,
                                 const std::exception& error,
                                 const std::string& raw) const;
  void bounds(long i, int64_t n, const mir::Expr& e,
              const char* label = nullptr) const;
  std::optional<SelectorSite> assign_site(const std::string& name,
                                          size_t dim) const;
  RangeSelection range_selection(const mir::Expr& index, int64_t extent,
                                 SelectorSite site, bool assign,
                                 const std::string& raw);
  std::vector<int64_t> check_dims(const mir::Expr& e, const Value& v) const;
  [[noreturn]] void check_shape_fail(const std::string& name) const;
  void exec_matching_dims(const mir::Stmt& st);
  void exec_check(const mir::Stmt& st);
  const DataMap::Entry* data_lookup(const std::string& name) const;
  Value read_data(const std::string& name, const std::string& raw);
  void exec_read_data(const mir::Stmt& st);
  Value call_reduce_sum(const mir::Expr& e);
  Value call_map_rect(const mir::Expr& e);
  MirInterp function_scope(bool propto);
  MirInterp udf_scope(const mir::Expr& e, const mir::FunDef*& f);
  Value call_udf(const mir::Expr& e);
  std::vector<Value> call_udf_values(const mir::Expr& e);
  Value eval_indexed(const mir::Expr& e);
  Value eval_fun(const mir::Expr& e);

  const std::map<std::string, const mir::FunDef*>& funs_;
  std::string where_;
  bool native_extrema_ = false;
  double* target_sink_ = nullptr;
  double* jacobian_sink_ = nullptr;
  double* magnitude_sink_ = nullptr;
  MirHooks hooks_;
  std::map<std::string, Value> env_;
  Value returned_;
  std::vector<Value> returned_values_;
  const std::map<std::string, Value>* parent_ = nullptr;
  std::map<std::string, std::vector<int64_t>> decl_dims_;
  std::map<std::string, AssignShape> assign_shape_;
  int udf_depth_ = 0;
  bool propto_ctx_ = true;
  bool refuse_propto_ = false;
  bool model_types_ = false;
  bool stdlib_ = false;
  bool stdlib_any_empty_ = false;
  int64_t stdlib_idx_ = 0;
  std::optional<CallTypes> call_types_;
  bool probe_ = false;
  mutable bool probe_failed_ = false;
  // The pruned copy of a @vectorize density that this scope runs under propto.
  std::shared_ptr<const mir::FunDef> own_fn_;
};

}  // namespace stanli

#endif
