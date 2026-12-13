// The MIR interpreter: one evaluator for every place stanli executes MIR
// directly instead of lowering it to ops.
//
// Six roles share it. The lowering runs it on `double` over the
// prepare_data statements (transformed data is DataOnly, so it reduces to
// concrete values before any op is emitted) and on data-only conditions,
// size expressions and admission probes inside log_prob. The solver kernels
// (ODE, DAE, algebra solver, quadrature) run it on `double` and on `var` to
// evaluate a callback at whatever points the solver picks, when the StanLIR
// lowerer could not compile the body (callback_compile.cpp). The
// interpreted write_array, standalone Stan functions, and constrained
// initialization use it too. One interpreter means one definition of
// indexing, broadcasting, statement semantics, and the function vocabulary;
// a function that works in transformed data works in an ODE body and vice
// versa.
//
// Values carry a real buffer, an int mirror where the value is integer, and
// dims (empty = scalar; matrices are column-major). On `double` the value
// type is DataMap::Entry itself, so the lowering reads interpreter results
// with no conversion. Anything the interpreter does not support raises a
// CompileError naming the construct, never a silent wrong answer.
#ifndef STANLI_MIR_INTERP_HPP
#define STANLI_MIR_INTERP_HPP

#include <stanli/execution_report.hpp>

#include <stanli/compile.hpp>
#include <stanli/container_shape.hpp>
#include <stanli/data.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/builtin_registry.hpp>
#include <stanli/function_registry.hpp>
#include <stanli/extrema_grouping.hpp>
#include <stanli/mir_message.hpp>
#include <stanli/assign_size.hpp>
#include <stanli/mir.hpp>
#include <stanli/optable.hpp>
#include <stanli/int_arith.hpp>
#include <stanli/kernel_call.hpp>
#include <stanli/stdlib_mir.hpp>
#include <stanli/structured_check.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace stanli {

template <typename T>
struct MirVal {
  bool is_int = false;
  std::vector<T> r;
  std::vector<int> i;
  std::vector<int64_t> dims;  // empty = scalar
};

// On double the value IS the data container's entry: interpreter results
// flow into the lowering (fills, shapes, int environments) without copies
// or conversions.
template <typename T>
struct MirValFor {
  using type = MirVal<T>;
};
template <>
struct MirValFor<double> {
  using type = DataMap::Entry;
};

template <typename T>
class MirInterp;

// Host hooks, all optional. The lowering installs the first three; the
// interpreted write_array installs the last two (they only fire on the
// double instantiation); the other roles install none.
struct MirHooks {
  // Fetch a data variable by name (FnReadData and bare data-block decls).
  std::function<const DataMap::Entry*(const std::string&)> data;
  // Variable fallback: the lowering's unrolled-loop indices, which live
  // outside the interpreter's environment.
  std::function<bool(const std::string&, long*)> int_var;
  // First shot at any StanLib call the host owns (RNG draws, which carry
  // state the pure interpreter must not). Return true when handled. The
  // interpreter making the call is passed in: a user-function body runs in
  // a sub-interpreter that inherits these hooks, and the call's arguments
  // live in that body's scope, not in whichever instance installed the hook.
  std::function<bool(MirInterp<double>&, const mir::Expr&, DataMap::Entry*)>
      fun;
  // First shot at any statement (FnReadParam and FnWriteParam in the
  // interpreted write_array). Return true when handled.
  std::function<bool(const mir::Stmt&)> stmt;
};

template <typename T>
class MirInterp {
  // A var interpreter runs a @vjp function's primal and pullback on doubles.
  template <typename U>
  friend class MirInterp;

 public:
  using Value = typename MirValFor<T>::type;

  MirInterp(const std::map<std::string, const mir::FunDef*>& funs,
            std::string where, MirHooks hooks = {})
      : funs_(funs), where_(std::move(where)), hooks_(std::move(hooks)) {
    record_interpreter_event(where_, "construction");
  }

  std::map<std::string, Value>& env() { return env_; }

  // min/max of a real container use Stan Math's Eigen reduction, as
  // CmdStan's generated code does, instead of a scalar fold. For the
  // interpreters whose values are the model's own results.
  void set_native_extrema(bool on) { native_extrema_ = on; }
  // Where `target +=` adds in write_array, which accumulates from 0 like
  // CmdStan's. Without one the statement is refused.
  void set_target_sink(T* sum) { target_sink_ = sum; }
  // Where `jacobian +=` and the callable `_jacobian` transforms add, in
  // user functions too, for a caller that evaluates the log density with
  // the Jacobian. Without one they add nothing, as in CmdStan's
  // write_array.
  void set_jacobian_sink(T* sum) { jacobian_sink_ = sum; }
  // Where every target and Jacobian term adds its absolute value, so that a
  // caller can tell how much rounding error the sum can carry.
  void set_magnitude_sink(double* sum) { magnitude_sink_ = sum; }

  // The caller's propto__ for this scope. Lowering sets it on entering a
  // user function body that it inlines.
  bool propto_context() const { return propto_ctx_; }
  void set_propto_context(bool on) { propto_ctx_ = on; }
  // Lowering evaluates model-block expressions here with doubles where
  // CmdStan may use vars, and the terms propto drops depend on which. So a
  // density that drops terms refuses rather than guess.
  void refuse_propto_densities() { refuse_propto_ = true; }
  // Decide which terms propto drops from the types CmdStan's log density
  // gives each argument, as the var instantiation does, while computing on
  // doubles.
  void set_model_types(bool on) { model_types_ = on; }

  // A host may bind a typed value directly and skip stanc's generated input
  // declaration/rebuild statements. Keep the declaration-owned geometry
  // that FnCheck needs separately: an empty JSON array cannot encode trailing
  // extents such as array[0] vector[3].
  void set_declared_dims(const std::string& name, std::vector<int64_t> dims) {
    decl_dims_[name] = std::move(dims);
  }

  // Names readable beneath env() without a copy. The first write to one
  // copies it into env(); the parent itself is never written.
  void set_parent_env(const std::map<std::string, Value>* parent) {
    parent_ = parent;
  }

  Value* find(const std::string& n) {
    auto it = env_.find(n);
    if (it != env_.end()) return &it->second;
    if (parent_ == nullptr) return nullptr;
    auto p = parent_->find(n);
    return p == parent_->end() ? nullptr : &(env_[n] = p->second);
  }
  const Value* lookup(const std::string& n) const {
    auto it = env_.find(n);
    if (it != env_.end()) return &it->second;
    if (parent_ == nullptr) return nullptr;
    auto p = parent_->find(n);
    return p == parent_->end() ? nullptr : &p->second;
  }

  void set_probe(bool on) {
    probe_ = on;
    probe_failed_ = false;
  }
  bool probe_failed() const { return probe_failed_; }
  void clear_probe_failed() const { probe_failed_ = false; }

  // Evaluate and coerce to a compile-time integer.
  long as_int(const mir::Expr& e) {
    Value v = eval(e);
    if (v.is_int && v.i.size() == 1) return v.i[0];
    if (v.r.size() == 1) return (long)val(v.r[0]);
    if (probe_) {
      probe_failed_ = true;
      return 0;
    }
    fail("expected int scalar", e.raw);
  }

  // Bind arguments positionally by their declared logical views and evaluate
  // the body to its return value. This is the ODE entry point: real-typed
  // parameters consume `args` in order, int-typed ones consume `int_args`.
  // `autodiff` says which formals are bound to vars; absent, all may be.
  std::vector<T> call(const mir::FunDef& f,
                      const std::vector<std::vector<T>>& args,
                      const std::vector<std::vector<int>>& int_args,
                      const std::vector<bool>* autodiff = nullptr) {
    // Positional calls are used by the ODE/RHS fallback, but their formals
    // have the same unknown Eigen-view provenance as an ordinary UDF's.
    // Keeping them below top-level depth prevents product lowering from
    // assuming a formal is an owning, address-zero vector.
    MirInterp sub = function_scope(propto_ctx_);
    sub.bind_argument_types(f, autodiff);
    if (f.arg_views.size() != f.arg_names.size())
      fail("function has incomplete unsized argument metadata: " + f.name);
    size_t ai = 0, ii = 0;
    for (size_t k = 0; k < f.arg_names.size(); ++k) {
      const mir::UnsizedView& view = f.arg_views[k];
      const bool is_int = view.leaf == mir::UnsizedLeaf::Int;
      Value v;
      if (is_int && ii < int_args.size()) {
        v.is_int = true;
        v.i = int_args[ii++];
        v.r.assign(v.i.begin(), v.i.end());
        if (view.depth != 0) v.dims = {(int64_t)v.i.size()};
      } else if (ai < args.size()) {
        v.r = args[ai++];
        if (view.depth != 0 || view.leaf != mir::UnsizedLeaf::Real)
          v.dims = {(int64_t)v.r.size()};
      }
      sub.env_[f.arg_names[k]] = std::move(v);
    }
    if (sub.exec_all(f.body) == Flow::Return) return std::move(sub.returned_.r);
    fail("function returned no value: " + f.name);
  }

  // Bind already-typed values positionally and preserve the complete return
  // value, including integer identity and logical dimensions.  Function's
  // public C++ entry point uses this path: DataMap::Entry is Value itself for
  // the double instantiation, so no host/container conversion is needed.
  Value call(const mir::FunDef& f, const std::vector<Value>& args,
             const std::vector<bool>* autodiff = nullptr) {
    if (f.arg_names.size() != args.size())
      fail("function argument count mismatch: " + f.name);
    if (f.results.size() > 1)
      fail(f.name + " returns several values; call it with call_values");
    MirInterp sub = function_scope(propto_ctx_);
    sub.bind_argument_types(f, autodiff);
    for (size_t k = 0; k < args.size(); ++k) {
      sub.env_[f.arg_names[k]] = args[k];
      sub.set_declared_dims(f.arg_names[k], args[k].dims);
    }
    if (sub.exec_all(f.body) == Flow::Return) return std::move(sub.returned_);
    fail("function returned no value: " + f.name);
  }

  // `call` for a function with several results: one value per result.
  std::vector<Value> call_values(const mir::FunDef& f,
                                 const std::vector<Value>& args) {
    if (f.arg_names.size() != args.size())
      fail("function argument count mismatch: " + f.name);
    MirInterp sub = function_scope(propto_ctx_);
    sub.bind_argument_types(f, nullptr);
    for (size_t k = 0; k < args.size(); ++k) {
      sub.env_[f.arg_names[k]] = args[k];
      sub.set_declared_dims(f.arg_names[k], args[k].dims);
    }
    if (sub.exec_all(f.body) != Flow::Return ||
        sub.returned_values_.size() != f.results.size())
      fail("function returned no values: " + f.name);
    return std::move(sub.returned_values_);
  }

  Value eval(const mir::Expr& e) {
    Value r;
    switch (e.kind) {
      case mir::Expr::LitInt:
        r.is_int = true;
        r.i = {(int)e.lit_i};
        r.r = {T((double)e.lit_i)};
        return r;
      case mir::Expr::LitReal:
        r.r = {T(e.lit)};
        return r;
      case mir::Expr::Var: {
        const Value* en = lookup(e.name);
        if (en) return *en;
        // The lowering evaluates data-only conditions of unrolled log_prob
        // loops here; the loop variables live in its own int environment.
        long iv = 0;
        if (hooks_.int_var && hooks_.int_var(e.name, &iv)) {
          r.is_int = true;
          r.i = {(int)iv};
          r.r = {T((double)iv)};
          return r;
        }
        if (probe_) {
          probe_failed_ = true;
          return r;
        }
        if (e.fn_type)
          fail("unsupported call taking the function " + e.name, e.raw);
        fail("unknown variable " + e.name + " (type " +
                 mir::type_spelling(e.unsized) + ")",
             e.raw);
      }
      case mir::Expr::TernaryIf: {
        const bool c = val(eval(e.args[0]).r.at(0)) != 0.0;
        return eval(e.args[c ? 1 : 2]);
      }
      case mir::Expr::EOr:
      case mir::Expr::EAnd: {
        // Short-circuit like the language does.
        const bool a = val(eval(e.args[0]).r.at(0)) != 0.0;
        bool v = a;
        if (e.kind == mir::Expr::EOr ? !a : a)
          v = val(eval(e.args[1]).r.at(0)) != 0.0;
        r.is_int = true;
        r.i = {v ? 1 : 0};
        r.r = {T(v ? 1.0 : 0.0)};
        return r;
      }
      case mir::Expr::Indexed:
        return eval_indexed(e);
      case mir::Expr::FunApp:
        return eval_fun(e);
      default:
        fail("unsupported expression", e.raw);
    }
  }

  // Execute a statement list to completion; a bare top-level Return (the
  // write_array emission guards end this way) stops it cleanly.
  void run(const std::vector<mir::Stmt>& body) { (void)exec_all(body); }

  // What a statement asks of the statements around it: go on to the next
  // one, leave or restart the enclosing loop, or leave the function with
  // `returned_`.
  enum class [[nodiscard]] Flow { Next, Return, Break, Continue };

  Flow exec(const mir::Stmt& st) {
    if constexpr (std::is_same_v<T, double>) {
      if (hooks_.stmt && hooks_.stmt(st)) return Flow::Next;
    }
    switch (st.kind) {
      case mir::Stmt::For: {
        const long lo = as_int(st.lower);
        // Match stanc's C++ for condition, including upper-bound effects on
        // the final failed test. Only the lower bound is evaluated once.
        // `long` is only 32-bit on Windows. A Stan loop ending at INT_MAX
        // must advance once more to fail its final condition without wrapping.
        for (int64_t v = lo; v <= as_int(st.upper); ++v) {
          Value lv;
          lv.is_int = true;
          lv.i = {(int)v};
          lv.r = {T((double)v)};
          env_[st.loopvar] = lv;
          const Flow flow = exec_all(st.body);
          if (flow == Flow::Return) return flow;
          if (flow == Flow::Break) break;
        }
        env_.erase(st.loopvar);
        return Flow::Next;
      }
      case mir::Stmt::IfElse: {
        const bool c = val(eval(st.cond).r.at(0)) != 0.0;
        if (c && !st.body.empty()) return exec(st.body[0]);
        if (!c && st.body.size() > 1) return exec(st.body[1]);
        return Flow::Next;
      }
      case mir::Stmt::Block:
      case mir::Stmt::SList:
        return exec_all(st.body);
      case mir::Stmt::While: {
        int64_t guard = 0;
        while (val(eval(st.cond).r.at(0)) != 0.0) {
          if (++guard > 100000000) fail("while loop did not terminate");
          const Flow flow = exec_all(st.body);
          if (flow == Flow::Return) return flow;
          if (flow == Flow::Break) break;
        }
        return Flow::Next;
      }
      case mir::Stmt::Return:
        returned_ = st.has_init ? eval(st.rhs) : Value{};
        returned_values_.clear();
        for (const mir::Expr& value : st.fn_args)
          returned_values_.push_back(eval(value));
        return Flow::Return;
      case mir::Stmt::Break:
        return Flow::Break;
      case mir::Stmt::Continue:
        return Flow::Continue;
      default:
        exec_simple(st);
        return Flow::Next;
    }
  }

  Flow exec_all(const std::vector<mir::Stmt>& body) {
    for (const auto& st : body)
      if (const Flow flow = exec(st); flow != Flow::Next) return flow;
    return Flow::Next;
  }

 private:
  void exec_simple(const mir::Stmt& st) {
    switch (st.kind) {
      case mir::Stmt::Decl: {
        // Keep the declaration's evaluated geometry available to its later
        // FnCheck. A flat FnReadData assignment intentionally erases runtime
        // dims, and JSON [] cannot carry trailing zero-batch leaf extents.
        std::vector<int64_t>& declared_dims = decl_dims_[st.decl_id];
        declared_dims.clear();
        declared_dims.reserve(st.decl_type.dims.size());
        for (const auto& d : st.decl_type.dims)
          declared_dims.push_back(as_int(d));
        const AssignShape shape = assign_shape(st.decl_type);
        if (shape.leaf == AssignLeaf::None)
          assign_shape_.erase(st.decl_id);
        else
          assign_shape_[st.decl_id] = shape;
        Value e;
        if (st.decl_type.base == "SInt" ||
            (st.decl_type.base == "SArray" && st.decl_type.elem_base == "SInt"))
          e.is_int = true;
        if (st.has_init && st.init.kind == mir::Expr::FunApp &&
            st.init.fn_lib == mir::Expr::Lib::Internal &&
            st.init.name == "FnReadData") {
          // Reads name the source data variable in their argument.
          e = read_data(st.init.args.at(0).lit_s, st.raw);
        } else if (st.has_init &&
                   !(st.init.kind == mir::Expr::FunApp &&
                     st.init.fn_lib == mir::Expr::Lib::Internal)) {
          const bool want_int = e.is_int;
          e = eval(st.init);
          check_assign_size(st.decl_id, declared_dims, e);
          if (want_int && !e.is_int) {
            // Declared int, computed through real arithmetic: coerce back.
            e.is_int = true;
            e.i.clear();
            for (const T& v : e.r) e.i.push_back((int)val(v));
          }
        } else if (const DataMap::Entry* dp =
                       udf_depth_ == 0 ? data_lookup(st.decl_id) : nullptr) {
          // A data block declaration. A function's local of the same name
          // is a new variable.
          e = from_entry(*dp);
        } else if (st.decl_type.base == "SInt" ||
                   st.decl_type.base == "SReal") {
          // Bare scalar decl. Reals fill with NaN, matching CmdStan's
          // uninitialized value: hmm_drive writes best_logp[1, K] where it
          // means best_logp[1, k], and its Viterbi only matches CmdStan's
          // because the never-written element loses every comparison.
          if (e.is_int) e.i = {std::numeric_limits<int>::min()};
          e.r = {e.is_int
                     ? T(static_cast<double>(std::numeric_limits<int>::min()))
                     : T(std::numeric_limits<double>::quiet_NaN())};
        } else if (!st.decl_type.base.empty()) {
          // Bare sized decl: allocate so element writes work; real elements
          // are NaN until written (see the scalar case above).
          int64_t n = 1;
          for (int64_t d : declared_dims) n *= d;
          e.r.assign(
              n, e.is_int
                     ? T(static_cast<double>(std::numeric_limits<int>::min()))
                     : T(std::numeric_limits<double>::quiet_NaN()));
          if (e.is_int) e.i.assign(n, std::numeric_limits<int>::min());
          e.dims = declared_dims;
        }
        env_[st.decl_id] = std::move(e);
        return;
      }
      case mir::Stmt::Assignment: {
        // Data reads: the FnReadData argument names the source variable.
        std::string read_name;
        std::function<void(const mir::Expr&)> scan = [&](const mir::Expr& x) {
          if (x.kind == mir::Expr::FunApp && x.name == "FnReadData" &&
              !x.args.empty())
            read_name = x.args[0].lit_s;
          for (const auto& a : x.args) scan(a);
        };
        scan(st.rhs);
        if (!read_name.empty()) {
          // The flat read buffer is consumed with sequential 1-D indexing
          // regardless of the source variable's shape.
          Value flat = read_data(read_name, st.raw);
          const auto declared = decl_dims_.find(st.lhs);
          if (declared != decl_dims_.end() && declared->second.empty())
            flat.dims.clear();
          else
            flat.dims = {(int64_t)std::max(flat.r.size(), flat.i.size())};
          env_[st.lhs] = std::move(flat);
          return;
        }
        if (st.lhs_idx.empty()) {
          assign_whole(st.lhs, eval(st.rhs));
          return;
        }
        Value* en = find(st.lhs);
        if (!en) fail("assignment to unknown " + st.lhs);
        Value v = eval(st.rhs);
        // A lone All replaces the complete container. Retain the declared
        // geometry and integer specialization owned by the destination:
        // replacing the Value object wholesale would let malformed MIR
        // resize or retag the declaration. The two-index matrix column form
        // remains on its existing path below.
        if (st.lhs_idx.size() == 1 &&
            st.lhs_idx[0].kind == mir::Expr::IndexAll) {
          if (en->dims.empty())
            fail("full-span assignment needs a container", st.raw);
          if (assign_shape_.count(st.lhs))
            check_assign_size(st.lhs, en->dims, v);
          // stan::model::assign checks sizes only against a destination
          // with elements; an empty one takes the right-hand side's size.
          if (en->r.empty() && en->i.empty() && !v.r.empty()) {
            if (v.dims.empty()) v.dims = {static_cast<int64_t>(v.r.size())};
            en->dims = v.dims;
            en->r.resize(v.r.size());
          }
          if (v.r.size() != en->r.size())
            fail("full-span assignment size mismatch", st.raw);
          if (v.dims != en->dims)
            fail("full-span assignment shape mismatch", st.raw);
          const bool target_is_int = en->is_int;
          en->r = std::move(v.r);
          en->i.clear();
          en->is_int = target_is_int;
          if (target_is_int) {
            en->i.reserve(en->r.size());
            if (v.is_int && v.i.size() == en->r.size()) {
              en->i = std::move(v.i);
            } else {
              for (const T& value : en->r)
                en->i.push_back(static_cast<int>(val(value)));
            }
          }
          return;
        }
        // Fix one or more leading dimensions of an N-D array and replace
        // the complete remaining container. For array[3] matrix[2,4] x,
        // x[i,j] is a row_vector[4] (implicit rest); x[i, :, :] spells the
        // same write with an explicit `:` for every remaining dimension.
        // First-index-fast storage makes those trailing values a strided
        // sequence at offset + prefix_stride*k.
        if (en->dims.size() >= 2 && !st.lhs_idx.empty()) {
          size_t prefix_len = 0;
          while (prefix_len < st.lhs_idx.size() &&
                 st.lhs_idx[prefix_len].kind == mir::Expr::IndexSingle)
            ++prefix_len;
          bool trailing_all = true;
          for (size_t d = prefix_len; d < st.lhs_idx.size(); ++d)
            if (st.lhs_idx[d].kind != mir::Expr::IndexAll) trailing_all = false;
          if (prefix_len > 0 && trailing_all && prefix_len < en->dims.size() &&
              (st.lhs_idx.size() == prefix_len ||
               st.lhs_idx.size() == en->dims.size())) {
            int64_t offset = 0, prefix_stride = 1;
            for (size_t d = 0; d < prefix_len; ++d) {
              const long i = as_int(st.lhs_idx[d].args[0]);
              if (i < 1 || i > en->dims[d])
                fail(uni_assign_error(st.lhs, d, i, en->dims[d],
                                      "indexed assignment index out of bounds"),
                     st.raw);
              offset += (i - 1) * prefix_stride;
              prefix_stride *= en->dims[d];
            }
            int64_t rest = 1;
            for (size_t d = prefix_len; d < en->dims.size(); ++d)
              rest *= en->dims[d];
            check_prefix_assign_size(st.lhs, prefix_len,
                                     st.lhs_idx.size() > prefix_len, en->dims,
                                     v);
            if (static_cast<int64_t>(v.r.size()) != rest)
              fail("indexed assignment size mismatch", st.raw);
            for (int64_t k = 0; k < rest; ++k) {
              const size_t dst =
                  static_cast<size_t>(offset + prefix_stride * k);
              en->r.at(dst) = v.r.at(static_cast<size_t>(k));
              if (en->is_int)
                en->i.at(dst) =
                    v.is_int && static_cast<size_t>(k) < v.i.size()
                        ? v.i[static_cast<size_t>(k)]
                        : static_cast<int>(val(v.r.at(static_cast<size_t>(k))));
            }
            return;
          }
        }
        if (st.lhs_idx.size() == 1 &&
            st.lhs_idx[0].kind == mir::Expr::IndexSingle) {
          const long ix = as_int(st.lhs_idx[0].args[0]);
          const int64_t extent = en->dims.empty()
                                     ? static_cast<int64_t>(en->r.size())
                                     : en->dims.front();
          if (ix < 1 || ix > extent)
            fail(uni_assign_error(st.lhs, 0, ix, extent,
                                  "indexed assignment index out of bounds"),
                 st.raw);
          en->r.at(ix - 1) = v.r.at(0);
          if (en->is_int) {
            en->i.at(ix - 1) =
                v.is_int && !v.i.empty() ? v.i[0] : (int)val(v.r.at(0));
          }
          return;
        }
        // General mixed-selection write through the shared index geometry:
        // any static combination of Single, All, Between, Upfrom, and Multi
        // selectors. The map enumerates destination cells in the
        // interpreter's first-index-fast storage, matching eval_indexed and
        // the RHS's logical order, so repeated indices deliberately retain
        // Stan's last-write-wins behavior. Validate the complete selection
        // before mutating the destination so a malformed index remains
        // atomic.
        if (!en->dims.empty() && st.lhs_idx.size() <= en->dims.size()) {
          std::vector<std::vector<int64_t>> selected(st.lhs_idx.size());
          std::vector<bool> drops(st.lhs_idx.size(), false);
          bool supported = true;
          for (size_t d = 0; supported && d < st.lhs_idx.size(); ++d) {
            const int64_t extent = en->dims[d];
            const mir::Expr& index = st.lhs_idx[d];
            if (d == 0 && assigns_to_array(st.lhs) &&
                (index.kind == mir::Expr::IndexAll ||
                 index.kind == mir::Expr::IndexBetween ||
                 index.kind == mir::Expr::IndexUpfrom ||
                 index.kind == mir::Expr::IndexMulti)) {
              select_leading_array(st.lhs, index, extent, v, selected[0],
                                   st.raw);
              continue;
            }
            if (index.kind == mir::Expr::IndexAll) {
              selected[d].reserve((size_t)extent);
              for (int64_t k = 0; k < extent; ++k) selected[d].push_back(k);
            } else if (index.kind == mir::Expr::IndexSingle) {
              const long one = as_int(index.args[0]);
              if (one < 1 || one > extent)
                fail(uni_assign_error(st.lhs, d, one, extent,
                                      "multi-index assignment index out of "
                                      "bounds"),
                     st.raw);
              selected[d].push_back(one - 1);
              drops[d] = true;
            } else if (index.kind == mir::Expr::IndexBetween ||
                       index.kind == mir::Expr::IndexUpfrom) {
              const RangeSelection range = range_selection(
                  index, extent,
                  assign_site(st.lhs, d).value_or(SelectorSite::Array), true,
                  st.raw);
              for (int64_t k = 0; k < range.count; ++k)
                selected[d].push_back(range.first - 1 + k);
            } else if (index.kind == mir::Expr::IndexMulti) {
              const Value positions = eval(index.args[0]);
              if (!positions.is_int)
                fail("multi-index assignment needs an int index array", st.raw);
              selected[d].reserve(positions.i.size());
              for (int one : positions.i) {
                if (one < 1 || one > extent)
                  fail("multi-index assignment index out of bounds", st.raw);
                selected[d].push_back(one - 1);
              }
            } else {
              supported = false;
            }
          }
          if (supported) {
            BuiltinIndexMap map;
            try {
              map = builtin_index_map(en->dims, 0, selected, drops,
                                      SliceStorageOrder::FirstIndexFast);
            } catch (const std::invalid_argument& error) {
              fail(std::string("multi-index assignment: ") + error.what(),
                   st.raw);
            }
            if (st.lhs_idx.size() == 1 && (int64_t)v.r.size() != map.count &&
                st.lhs_idx[0].kind != mir::Expr::IndexSingle &&
                st.lhs_idx[0].kind != mir::Expr::IndexAll)
              throw std::invalid_argument(selected_assign_size_message(
                  st.lhs, st.lhs_idx[0].kind == mir::Expr::IndexBetween,
                  st.lhs_idx[0].kind == mir::Expr::IndexUpfrom,
                  assigns_to_array(st.lhs), map.count,
                  static_cast<int64_t>(v.r.size())));
            if ((int64_t)v.r.size() != map.count ||
                (!map.dimensions.empty() && v.dims != map.dimensions))
              fail("multi-index assignment size mismatch", st.raw);
            for (int64_t k = 0; k < map.count; ++k) {
              const size_t dst = static_cast<size_t>(
                  map.kind == BuiltinSliceMap::Kind::Contiguous ? map.offset + k
                  : map.kind == BuiltinSliceMap::Kind::Strided
                      ? map.offset + k * map.stride
                      : map.gather[(size_t)k]);
              en->r.at(dst) = v.r[(size_t)k];
              if (en->is_int)
                en->i.at(dst) = v.is_int && (size_t)k < v.i.size()
                                    ? v.i[(size_t)k]
                                    : (int)val(v.r[(size_t)k]);
            }
            return;
          }
        }
        {
          std::string what = "unsupported indexed assignment: dims=" +
                             std::to_string(en->dims.size());
          for (const auto& ix : st.lhs_idx) what += " [" + ix.name + "]";
          fail(what, st.raw);
        }
      }
      case mir::Stmt::NRFunApp:
        // Constraint checks are not executed here, but reject() and
        // print() are: a `reject` in transformed data is how a model
        // validates its data, and CmdStan fails to construct the model
        // there rather than sampling from a model whose data is wrong.
        // Skipping it would mean stanli happily sampled a model CmdStan
        // refuses to build.
        if (const auto action = message_action(mir::internal_name(st))) {
          std::vector<Value> values;
          std::vector<MessageShape> shapes;
          const MessageSpec spec = lower_message_arguments(
              st.fn_args, st.print_layout,
              [&](const mir::Expr& message_argument) {
                // A stdlib message prints fixed6(x) as std::to_string(x).
                const bool fixed6 =
                    stdlib_ && message_argument.kind == mir::Expr::FunApp &&
                    message_argument.fn_lib == mir::Expr::Lib::StanLib &&
                    message_argument.name == "fixed6" &&
                    message_argument.args.size() == 1;
                const mir::Expr& argument =
                    fixed6 ? message_argument.args[0] : message_argument;
                values.push_back(eval(argument));
                MessageShape shape;
                shape.fixed6 = fixed6;
                shape.column_major = true;
                shape.integer = message_integer(argument);
                if (!message_scalar(argument))
                  shape.dims = values.back().dims.empty()
                                   ? std::vector<int64_t>{static_cast<int64_t>(
                                         values.back().r.size())}
                                   : values.back().dims;
                shapes.push_back(std::move(shape));
              });
          const std::string message = render_message(
              spec, values.size(),
              [&](size_t k) -> const MessageShape& { return shapes[k]; },
              [&](size_t k, int64_t i) {
                return val(values[k].r[static_cast<size_t>(i)]);
              });
          if (stdlib_ && *action == MessageAction::Fatal)
            throw_message(MessageError::InvalidArgument, message);
          execute_message(*action, message);
          return;
        }
        if (mir::internal_name(st) == "FnReadData") {
          exec_read_data(st);
          return;
        }
        if (mir::internal_name(st) == "FnCheck") {
          exec_check(st);
          return;
        }
        if (mir::library_name(st) == "check_matching_dims") {
          exec_matching_dims(st);
          return;
        }
        // These size-validation statements remain a narrow compatibility
        // debt. `check_greater_or_equal` is only a static shape check in the
        // existing newtrans input; the function name is not generally pure.
        // New names must never silently join this list.
        if (mir::internal_name(st) == "FnValidateSize") {
          if (st.fn_args.size() != 3 ||
              st.fn_args[0].kind != mir::Expr::LitStr ||
              st.fn_args[1].kind != mir::Expr::LitStr)
            fail("malformed FnValidateSize", st.raw);
          stan::math::validate_non_negative_index(
              st.fn_args[0].lit_s.c_str(), st.fn_args[1].lit_s.c_str(),
              static_cast<int>(as_int(st.fn_args[2])));
          return;
        }
        if (mir::internal_name(st) == "FnValidateSizePositive") {
          if (st.fn_args.size() != 3 ||
              st.fn_args[0].kind != mir::Expr::LitStr ||
              st.fn_args[1].kind != mir::Expr::LitStr)
            fail("malformed FnValidateSizePositive", st.raw);
          stan::math::validate_positive_index(
              st.fn_args[0].lit_s.c_str(), st.fn_args[1].lit_s.c_str(),
              static_cast<int>(as_int(st.fn_args[2])));
          return;
        }
        if (mir::library_name(st) == "check_greater_or_equal") {
          if (st.fn_args.size() != 4 ||
              st.fn_args[0].kind != mir::Expr::LitStr ||
              st.fn_args[1].kind != mir::Expr::LitStr)
            fail("malformed check_greater_or_equal", st.raw);
          stan::math::check_greater_or_equal(
              st.fn_args[0].lit_s.c_str(), st.fn_args[1].lit_s.c_str(),
              as_int(st.fn_args[2]), as_int(st.fn_args[3]));
          return;
        }
        if (mir::internal_name(st) == "FnValidateSizeUnitVector") {
          if (st.fn_args.size() != 3 ||
              st.fn_args[0].kind != mir::Expr::LitStr ||
              st.fn_args[1].kind != mir::Expr::LitStr)
            fail("malformed FnValidateSizeUnitVector", st.raw);
          stan::math::validate_unit_vector_index(
              st.fn_args[0].lit_s.c_str(), st.fn_args[1].lit_s.c_str(),
              static_cast<int>(as_int(st.fn_args[2])));
          return;
        }
        if (const auto call = mir::user_defined_statement_call(st)) {
          call_udf(*call);
          return;
        }
        fail("unsupported statement function " + st.fn_name, st.raw);
      case mir::Stmt::Skip:
        return;  // constraint checks are not executed here
      case mir::Stmt::MultiAssign: {
        if (st.rhs.fn_lib != mir::Expr::Lib::UserDefined &&
            st.rhs.fn_lib != mir::Expr::Lib::StanLib)
          fail(st.rhs.name + ", which returns a tuple, is not supported yet",
               st.raw);
        std::vector<Value> values = st.rhs.fn_lib == mir::Expr::Lib::StanLib
                                        ? library_values(st.rhs)
                                        : call_udf_values(st.rhs);
        if (values.size() != st.fn_args.size())
          fail(st.rhs.name + " returned the wrong number of values", st.raw);
        for (size_t k = 0; k < values.size(); ++k)
          assign_whole(st.fn_args[k].name, std::move(values[k]));
        return;
      }
      case mir::Stmt::TargetPE:
        if (!target_sink_)
          fail("target += is not available in " + where_, st.raw);
        if (st.jacobian && !jacobian_sink_) return;
        {
          T* const sink = st.jacobian ? jacobian_sink_ : target_sink_;
          const Value terms = eval(st.target);
          if (magnitude_sink_)
            for (const T& term : terms.r)
              *magnitude_sink_ += std::abs(val(term));
          if constexpr (std::is_same_v<T, double>) {
            // A long container adds its compensated sum, as OP_SUM_VEC does
            // on the graph and in the register program.
            const auto n = static_cast<int64_t>(terms.r.size());
            if (n > kPlainSumMax) {
              *sink += compensated_sum(terms.r.data(), n);
              return;
            }
          }
          for (const T& term : terms.r) *sink += term;
        }
        return;
      default:
        fail("unsupported statement", st.raw);
    }
  }

  // `lhs = v` for a whole variable.
  void assign_whole(const std::string& lhs, Value v) {
    if (const Value* current = lookup(lhs))
      check_assign_size(
          lhs,
          current->dims.empty()
              ? std::vector<int64_t>{static_cast<int64_t>(
                    std::max(current->r.size(), current->i.size()))}
              : current->dims,
          v);
    // A declared numeric type stays fixed for its whole lifetime. The
    // RHS's own representation can differ: MirInterp's binary ops use
    // real registers, while an all-integer array literal is tagged int.
    // Preserve int destinations as before, and apply Stan's implicit
    // int-to-real promotion when assigning into a real destination.
    const Value* existing = lookup(lhs);
    if (existing && existing->is_int && !v.is_int) {
      v.is_int = true;
      v.i.clear();
      for (const T& x : v.r) v.i.push_back((int)val(x));
    } else if (existing && !existing->is_int && v.is_int) {
      v.is_int = false;
      v.i.clear();
    }
    env_[lhs] = std::move(v);
  }

  FunctionArgumentShape function_argument_shape(const mir::Expr& source,
                                                const Value& value) const {
    return function_argument_shape(source, value.is_int, value.dims,
                                   static_cast<int64_t>(value.r.size()));
  }
  // The same shape from the facts it depends on, so that a caller can
  // describe a named value without copying its storage.
  FunctionArgumentShape function_argument_shape(
      const mir::Expr& source, bool is_int, const std::vector<int64_t>& dims,
      int64_t storage) const {
    const FunctionArgumentKind kind =
        source.unsized.leaf == mir::UnsizedLeaf::Int || is_int
            ? FunctionArgumentKind::Integer
            : FunctionArgumentKind::Real;
    FunctionContainerKind container = FunctionContainerKind::Scalar;
    FunctionContainerKind leaf = FunctionContainerKind::Scalar;
    std::vector<int64_t> dimensions = dims;
    if (source.unsized.depth != 0) {
      container = FunctionContainerKind::Array;
      if (source.unsized.leaf == mir::UnsizedLeaf::Vector)
        leaf = FunctionContainerKind::Vector;
      else if (source.unsized.leaf == mir::UnsizedLeaf::RowVector)
        leaf = FunctionContainerKind::RowVector;
      else if (source.unsized.leaf == mir::UnsizedLeaf::Matrix)
        leaf = FunctionContainerKind::Matrix;
    } else if (source.unsized.leaf == mir::UnsizedLeaf::Vector) {
      container = FunctionContainerKind::Vector;
    } else if (source.unsized.leaf == mir::UnsizedLeaf::RowVector) {
      container = FunctionContainerKind::RowVector;
    } else if (source.unsized.leaf == mir::UnsizedLeaf::Matrix) {
      container = FunctionContainerKind::Matrix;
    } else {
      // Legacy hand-built MIR may only carry the old string type; kind the
      // container from the evaluated value where even that is missing, the
      // way the metadata-free dispatch tail kinds integers.
      if (mir::is_unsized(source, mir::UnsizedLeaf::Vector))
        container = FunctionContainerKind::Vector;
      else if (mir::is_unsized(source, mir::UnsizedLeaf::RowVector))
        container = FunctionContainerKind::RowVector;
      else if (mir::is_unsized(source, mir::UnsizedLeaf::Matrix) ||
               dims.size() == 2)
        container = FunctionContainerKind::Matrix;
      else
        container = dims.empty() && storage == 1
                        ? FunctionContainerKind::Scalar
                        : FunctionContainerKind::Vector;
      if (container == FunctionContainerKind::Matrix && dimensions.size() != 2)
        dimensions = dims;
      if (container == FunctionContainerKind::Vector && dimensions.empty())
        dimensions = {storage};
    }
    return make_function_shape(kind, container, leaf, std::move(dimensions),
                               storage);
  }

  // Invoke a probability function through its registered policy. Most use
  // the same graph-kernel CALL bridge as runtime-control programs; the
  // all-integer policy instead calls the shared evaluator because there is no
  // differentiable input on which to hang a graph operation.
  Value density_eval(const mir::Expr& e, const DensitySpec& spec) {
    if ((int)e.args.size() != spec.arity)
      fail(e.name + ": wrong number of arguments", e.raw);
    std::vector<Value> values;
    values.reserve(e.args.size());
    for (const mir::Expr& arg : e.args) values.push_back(eval(arg));
    const auto ints = [&](size_t k) {
      if (!values[k].is_int || (values[k].i.empty() && !values[k].r.empty()))
        fail(e.name + ": integer argument is not integer-valued", e.raw);
      return values[k].i;
    };
    std::vector<DensityCallArgument> plan_arguments;
    plan_arguments.reserve(values.size());
    try {
      for (size_t k = 0; k < values.size(); ++k) {
        DensityCallArgument argument;
        argument.shape = function_argument_shape(e.args[k], values[k]);
        argument.scalar = e.args[k].unsized.depth == 0;
        argument.data_only = e.args[k].data_only;
        argument.active = autodiff(e.args[k]);
        if (spec.evaluation == DensityEvaluationPolicy::AllInteger ||
            k < static_cast<size_t>(spec.integer_args)) {
          argument.integers = ints(k);
          // Metadata-free MIR claims depth 0 everywhere; a multi-value
          // integer group is a container whatever the source says.
          if (argument.integers.size() > 1) argument.scalar = false;
        }
        plan_arguments.push_back(std::move(argument));
      }
    } catch (const std::exception& error) {
      fail_builtin(e.name, error, e.raw);
    }
    DensityCallPlan plan;
    try {
      plan = density_call_plan(spec, plan_arguments, propto(e));
    } catch (const DensitySizeError& error) {
      reject(MessageError::InvalidArgument, e.name + ": " + error.what(),
             e.raw);
    } catch (const std::exception& error) {
      fail_builtin(e.name, error, e.raw);
    }
    if (spec.evaluation == DensityEvaluationPolicy::AllInteger) {
      Value result;
      result.r = {T(evaluate_packed_all_integer_density(
          spec.all_integer, plan.idata.data(),
          static_cast<int64_t>(plan.idata.size()),
          AllIntegerMode::of(plan.variant).propto))};
      return result;
    }
    if (plan.empty_result) {
      Value result;
      result.r = {T(0.0)};
      return result;
    }
    std::vector<std::vector<T>> inputs;
    inputs.reserve(e.args.size() - (size_t)spec.integer_args);
    for (size_t k = (size_t)spec.integer_args; k < e.args.size(); ++k) {
      std::vector<T> input;
      if (spec.shape == DensityShape::Categorical && k == 0) {
        input.reserve(values[k].i.size());
        for (int value : values[k].i) input.push_back(T((double)value));
      } else {
        input = values[k].r;
      }
      if (e.args[k].unsized.depth != 0 && values[k].dims.size() > 1)
        input = graph_container_order(input, values[k].dims,
                                      e.args[k].unsized.depth);
      inputs.push_back(std::move(input));
    }

    Value result;
    result.r = {run_kernel_call(e, spec.opcode, plan.variant,
                                plan.activity_mask, std::move(plan.idata),
                                std::move(inputs), 1)[0]};
    return result;
  }

  // A call of a Stan function that runtime/stdlib defines, as
  // Lowerer::stdlib_call lowers it; nothing for any other call.
  std::optional<Value> stdlib_call(const mir::Expr& e) {
    std::vector<mir::UnsizedView> views;
    for (const mir::Expr& a : e.args) views.push_back(a.unsized);
    bool elementwise = false;
    const mir::FunDef* f = stdlib_overload(e.name, views, &elementwise);
    if (f == nullptr) return std::nullopt;
    if (e.args.size() != f->arg_names.size())
      fail(e.name + " arity mismatch", e.raw);
    std::vector<Value> values;
    std::vector<bool> types;
    bool any_empty = false;
    // For an elementwise call, the containers' shape, which the result
    // takes.
    std::optional<std::vector<int64_t>> shape;
    std::optional<size_t> count;
    for (size_t k = 0; k < e.args.size(); ++k) {
      Value v = eval(e.args[k]);
      const mir::UnsizedView& view = e.args[k].unsized;
      if (view.depth > 0 || (view.leaf != mir::UnsizedLeaf::Int &&
                             view.leaf != mir::UnsizedLeaf::Real)) {
        const size_t n = v.is_int ? v.i.size() : v.r.size();
        any_empty = any_empty || n == 0;
        if (elementwise) {
          // Containers of different extents: Stan Math's size check
          // rejects the call (stdlib_overload).
          if (shape && (*shape != v.dims || *count != n)) return std::nullopt;
          if (!shape) shape = v.dims, count = n;
          v.dims = {(int64_t)n};
        }
      }
      if (v.is_int && f->arg_views[k].leaf != mir::UnsizedLeaf::Int) {
        v.r.clear();
        for (int x : v.i) v.r.push_back(T((double)x));
        v.i.clear();
        v.is_int = false;
      }
      types.push_back(autodiff(e.args[k]));
      values.push_back(std::move(v));
    }
    // The stdlib's functions call each other, not the model's.
    MirInterp sub(stdlib_functions(e.name), where_, hooks_);
    sub.native_extrema_ = native_extrema_;
    sub.udf_depth_ = udf_depth_ + 1;
    sub.propto_ctx_ = propto(e);
    sub.refuse_propto_ = refuse_propto_;
    sub.model_types_ = model_types_;
    sub.stdlib_ = true;
    sub.stdlib_any_empty_ = any_empty;
    const bool any_var =
        std::any_of(types.begin(), types.end(), [](bool b) { return b; });
    std::optional<mir::FunDef> check_only;
    if (sub.propto_ctx_ && !any_var && !shape)
      check_only = mir::density_check_only_prefix(*f);
    std::vector<Value> out =
        sub.invoke(check_only ? *check_only : *f, std::move(values), types);
    if (out.size() != 1) fail(e.name + " returned no value", e.raw);
    if (shape) out[0].dims = *shape;
    return std::move(out[0]);
  }

  // A stdlib intrinsic, called inside a stdlib function.
  Value stdlib_intrinsic_eval(const mir::Expr& e) {
    Value r;
    const auto integer = [&](bool b) {
      r.is_int = true;
      r.i = {b ? 1 : 0};
      r.r = {T(b ? 1.0 : 0.0)};
      return r;
    };
    if (e.name == "any_empty") return integer(stdlib_any_empty_);
    // Nothing here vectorizes a check yet: every argument is a scalar.
    if (e.name == "stanli_idx") return integer(false);
    // fixed6 formats its argument in a message; elsewhere it is the value.
    if (e.name == "fixed6" && e.args.size() == 1) {
      Value v = eval(e.args[0]);
      if (v.is_int) {
        v.r = {T((double)v.i.at(0))};
        v.i.clear();
        v.is_int = false;
      }
      return v;
    }
    if (e.name == "ldlt_d" && e.args.size() == 1) {
      const Value a = eval(e.args[0]);
      if (a.dims.size() != 2 || a.dims[0] != a.dims[1])
        fail("ldlt_d of a matrix that is not square", e.raw);
      const int64_t n = a.dims[0];
      Eigen::MatrixXd m(n, n);
      for (int64_t k = 0; k < n * n; ++k) m.data()[k] = val(a.r.at(k));
      const Eigen::VectorXd d = stdlib_ldlt_d(m);
      r.dims = {n};
      for (int64_t k = 0; k < n; ++k) r.r.push_back(T(d[k]));
      return r;
    }
    fail("stdlib intrinsic " + e.name, e.raw);
  }

  // f's results for these arguments (`types`: which are autodiff), in this
  // scope: through its pullback where vjp_eval applies, otherwise by
  // running its body.
  std::vector<Value> invoke(const mir::FunDef& f, std::vector<Value> values,
                            const std::vector<bool>& types) {
    if (std::optional<std::vector<Value>> out =
            vjp_eval(f, values, types, propto_ctx_))
      return std::move(*out);
    bind_argument_types(f, &types);
    for (size_t i = 0; i < values.size(); ++i)
      env_[f.arg_names[i]] = std::move(values[i]);
    const Flow flow = exec_all(f.body);
    if (f.results.size() > 1) {
      if (flow != Flow::Return || returned_values_.size() != f.results.size())
        fail(f.name + " returned no values");
      return std::move(returned_values_);
    }
    if (flow != Flow::Return) fail(f.name + " returned no value");
    return {std::move(returned_)};
  }

  // A call of f, which has @vjp(g), on var arguments of which one that
  // takes an adjoint is autodiff: f's body on the arguments' values, its
  // results as new vars, and one callback in the reverse pass that runs g
  // on the values, the results and their adjoints, and adds what g returns
  // to the arguments' adjoints. Nothing differentiates f's body, as in the
  // lowering's CustomVjp. Nothing for any other call or scalar type.
  std::optional<std::vector<Value>> vjp_eval(const mir::FunDef& f,
                                             const std::vector<Value>& values,
                                             const std::vector<bool>& types,
                                             bool propto) {
    if constexpr (!std::is_same_v<T, stan::math::var>) {
      return std::nullopt;
    } else {
      const std::string* g_name = f.vjp_fn();
      if (g_name == nullptr || f.results.empty()) return std::nullopt;
      // stanc3's rule: the arguments that are neither data nor integers
      // take an adjoint, and g returns one per such argument, in order.
      std::vector<size_t> diff;
      bool any = false;
      for (size_t k = 0; k < f.arg_views.size(); ++k) {
        if (f.arg_data_only[k] || f.arg_views[k].leaf == mir::UnsizedLeaf::Int)
          continue;
        diff.push_back(k);
        any = any || (types[k] && !values[k].is_int);
      }
      if (!any) return std::nullopt;
      std::vector<mir::UnsizedView> g_views = f.arg_views;
      g_views.insert(g_views.end(), f.results.begin(), f.results.end());
      g_views.insert(g_views.end(), f.results.begin(), f.results.end());
      const mir::FunDef* g = nullptr;
      for (const auto& [key, def] : funs_) {
        if (def->name != *g_name || def->arg_views.size() != g_views.size())
          continue;
        bool same = true;
        for (size_t k = 0; same && k < g_views.size(); ++k)
          same = def->arg_views[k].depth == g_views[k].depth &&
                 def->arg_views[k].leaf == g_views[k].leaf;
        if (same) g = def;
      }
      if (g == nullptr || g->results.size() != diff.size())
        fail(f.name + ": no definition of its @vjp function " + *g_name +
             " takes these argument types");
      const auto entry = [](const Value& v) {
        DataMap::Entry d;
        d.is_int = v.is_int;
        d.i = v.i;
        d.dims = v.dims;
        for (const T& x : v.r) d.r.push_back(val(x));
        return d;
      };
      std::vector<DataMap::Entry> x;
      for (const Value& v : values) x.push_back(entry(v));
      MirInterp<double> primal(funs_, where_);
      primal.native_extrema_ = native_extrema_;
      primal.udf_depth_ = udf_depth_ + 1;
      primal.propto_ctx_ = propto;
      // include_summand in f's body sees the actual argument types.
      primal.model_types_ = true;
      primal.stdlib_ = stdlib_;
      primal.stdlib_any_empty_ = stdlib_any_empty_;
      const std::vector<DataMap::Entry> y = primal.invoke(f, x, types);
      // What the callback keeps lives in the arena, which recover_memory
      // frees: each value of g's arguments x... and y... in order, then per
      // argument whether it is an int, its value count, its rank and its
      // extents.
      stan::arena_t<std::vector<double>> data;
      stan::arena_t<std::vector<int64_t>> meta;
      const auto pack = [&](const DataMap::Entry& d) {
        meta.push_back(d.is_int ? 1 : 0);
        if (d.is_int) {
          meta.push_back((int64_t)d.i.size());
          for (int v : d.i) data.push_back(v);
        } else {
          meta.push_back((int64_t)d.r.size());
          data.insert(data.end(), d.r.begin(), d.r.end());
        }
        meta.push_back((int64_t)d.dims.size());
        meta.insert(meta.end(), d.dims.begin(), d.dims.end());
      };
      for (const DataMap::Entry& d : x) pack(d);
      for (const DataMap::Entry& d : y) pack(d);
      // The adjoints that g's results go to, one per value of each
      // argument that takes one; null where the argument is not autodiff.
      stan::arena_t<std::vector<stan::math::vari*>> xs;
      for (size_t k : diff)
        for (size_t i = 0; i < x[k].r.size() || i < x[k].i.size(); ++i)
          xs.push_back(types[k] && !values[k].is_int ? values[k].r[i].vi_
                                                     : nullptr);
      std::vector<Value> out;
      stan::arena_t<std::vector<stan::math::vari*>> ys;
      for (const DataMap::Entry& d : y) {
        Value o;
        o.dims = d.dims;
        for (double v : d.r) {
          o.r.push_back(stan::math::var(v));
          ys.push_back(o.r.back().vi_);
        }
        out.push_back(std::move(o));
      }
      const std::map<std::string, const mir::FunDef*>* funs = &funs_;
      const bool stdlib = stdlib_;
      const size_t n_args = x.size();
      stan::math::reverse_pass_callback([g, funs, stdlib, n_args, data, meta,
                                         xs, ys]() {
        std::vector<DataMap::Entry> args;
        size_t at = 0, m = 0;
        while (m < meta.size()) {
          DataMap::Entry d;
          d.is_int = meta[m++] != 0;
          const int64_t n = meta[m++];
          for (int64_t i = 0; i < n; ++i, ++at) {
            d.r.push_back(data[at]);
            if (d.is_int) d.i.push_back((int)data[at]);
          }
          const int64_t rank = meta[m++];
          for (int64_t i = 0; i < rank; ++i) d.dims.push_back(meta[m++]);
          args.push_back(std::move(d));
        }
        // dy: each result's shape, with its adjoints.
        size_t next = 0;
        const size_t n_results = args.size() - n_args;
        for (size_t j = 0; j < n_results; ++j) {
          DataMap::Entry dy = args[n_args + j];
          for (double& v : dy.r) v = ys[next++]->adj_;
          args.push_back(std::move(dy));
        }
        MirInterp<double> pullback(*funs, "@vjp pullback");
        pullback.stdlib_ = stdlib;
        const std::vector<DataMap::Entry> dx = pullback.invoke(
            *g, std::move(args), std::vector<bool>(g->arg_names.size(), false));
        size_t k = 0;
        for (const DataMap::Entry& d : dx)
          for (double v : d.r) {
            if (k < xs.size() && xs[k] != nullptr) xs[k]->adj_ += v;
            ++k;
          }
      });
      return out;
    }
  }

  Value wiener_packed_eval(const mir::Expr& e, const WienerForm& form) {
    const int nargs = form.reals;
    std::vector<Value> values;
    values.reserve(e.args.size());
    for (const mir::Expr& arg : e.args) values.push_back(eval(arg));
    for (Value& v : values)
      if (v.is_int && v.r.size() != v.i.size()) {
        v.r.clear();
        for (int value : v.i) v.r.push_back(T((double)value));
      }
    int64_t lanes = 1;
    for (int k = 0; k < nargs; ++k)
      lanes = std::max<int64_t>(lanes, (int64_t)values[k].r.size());
    int active = 0;
    std::vector<T> packed;
    packed.reserve((size_t)(nargs * lanes));
    for (int k = 0; k < nargs; ++k) {
      if ((int64_t)values[k].r.size() != lanes)
        fail(e.name + ": arguments differ in length", e.raw);
      if (autodiff(e.args[k])) active |= 1 << k;
      packed.insert(packed.end(), values[k].r.begin(), values[k].r.end());
    }
    const T precision = form.has_precision ? values[(size_t)nargs].r.at(0)
                                           : T(form.default_precision);
    const bool propto = form.kind == WienerKind::Lpdf && this->propto(e);
    std::vector<std::vector<T>> inputs;
    inputs.push_back(std::move(packed));
    inputs.push_back({precision});
    Value result;
    result.r = {run_kernel_call(
        e, OP_WIENER_PACKED_LPDF, 0, active ? 0x1 : 0,
        {nargs, (int)lanes, active, propto ? 1 : 0, (int)form.kind},
        std::move(inputs), 1)[0]};
    return result;
  }

  // How Stan Math's Eigen reduction groups a sum over a vector, row vector
  // or matrix operand, with the phase offset; nullopt for any other operand.
  static std::optional<std::pair<SumGrouping, int64_t>> eigen_sum_grouping(
      const mir::Expr& operand) {
    if (!mir::eigen_leaf(operand) || operand.unsized.depth != 0)
      return std::nullopt;
    ExpressionLayout layout = mir::source_expression_layout(operand);
    const mir::Expr* base = &operand;
    if (base->kind == mir::Expr::Indexed && !base->args.empty() &&
        base->args[0].unsized.depth > 0)
      base = &base->args[0];
    CallableTransformSpec transform;
    if (base->kind == mir::Expr::FunApp &&
        callable_transform(base->name, &transform))
      layout = ExpressionLayout::direct();
    return sum_grouping(layout);
  }

  // The exp-quad, Matern and exponential covariances. L is one length scale
  // or a std::vector with one per dimension.
  template <typename P, typename L>
  static Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> gp_family_cov(
      GpCov family, const P& pts, const T& sigma, const L& length_scale) {
    switch (family) {
      case kGpMatern32:
        return stan::math::gp_matern32_cov(pts, sigma, length_scale);
      case kGpMatern52:
        return stan::math::gp_matern52_cov(pts, sigma, length_scale);
      case kGpExponential:
        return stan::math::gp_exponential_cov(pts, sigma, length_scale);
      default:
        return stan::math::gp_exp_quad_cov(pts, sigma, length_scale);
    }
  }
  template <typename P, typename L>
  static Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> gp_family_cov(
      GpCov family, const P& x1, const P& x2, const T& sigma,
      const L& length_scale) {
    switch (family) {
      case kGpMatern32:
        return stan::math::gp_matern32_cov(x1, x2, sigma, length_scale);
      case kGpMatern52:
        return stan::math::gp_matern52_cov(x1, x2, sigma, length_scale);
      case kGpExponential:
        return stan::math::gp_exponential_cov(x1, x2, sigma, length_scale);
      default:
        return stan::math::gp_exp_quad_cov(x1, x2, sigma, length_scale);
    }
  }

  // gp_*_cov(x1, x2, sigma, length_scale[, period]): the cross-covariance
  // form, always through Stan Math.
  Value gp_cross_cov(const mir::Expr& e, GpCov family) {
    using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
    const auto points = [&](const Value& x) {
      const int64_t N = x.dims.size() == 2 ? x.dims[0] : (int64_t)x.r.size();
      const int64_t D = x.dims.size() == 2 ? x.dims[1] : 1;
      std::vector<Vec> pts((size_t)N, Vec((Eigen::Index)D));
      for (int64_t n = 0; n < N; ++n)
        for (int64_t d = 0; d < D; ++d)
          pts[(size_t)n]((Eigen::Index)d) = x.r.at((size_t)(n + N * d));
      return pts;
    };
    const std::vector<Vec> x1 = points(eval(e.args[0]));
    const std::vector<Vec> x2 = points(eval(e.args[1]));
    const T sigma = eval(e.args[2]).r.at(0);
    const Value rho = eval(e.args[3]);
    Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> c;
    if (family == kGpPeriodic)
      c = stan::math::gp_periodic_cov(x1, x2, sigma, rho.r.at(0),
                                      eval(e.args[4]).r.at(0));
    else if (e.args[3].unsized.depth == 1)
      c = gp_family_cov(family, x1, x2, sigma, rho.r);
    else
      c = gp_family_cov(family, x1, x2, sigma, rho.r.at(0));
    Value o;
    o.dims = {(int64_t)c.rows(), (int64_t)c.cols()};
    o.r.resize((size_t)c.size());
    for (Eigen::Index j = 0; j < c.cols(); ++j)
      for (Eigen::Index i = 0; i < c.rows(); ++i)
        o.r[(size_t)(j * c.rows() + i)] = c(i, j);
    return o;
  }

  // Bind and execute one graph-kernel CALL over materialized inputs. Shared
  // by density_eval and builtin_kernel_eval: the double interpreter runs the
  // kernel forward directly and the var interpreter replays it through the
  // same nested-tape adapter the register machine uses.
  std::vector<T> run_kernel_call(const mir::Expr& e, uint16_t opcode,
                                 uint8_t variant, uint8_t adjoint_mask,
                                 std::vector<int> idata,
                                 std::vector<std::vector<T>> inputs,
                                 int64_t out_len) {
    KernelCall call;
    call.opcode = opcode;
    call.variant = variant;
    call.input_adjoint_mask = adjoint_mask;
    call.n_in = (int8_t)inputs.size();
    int32_t next = 0;
    for (size_t k = 0; k < inputs.size(); ++k) {
      call.in[k] = next;
      call.in_len[k] = (int32_t)inputs[k].size();
      next += call.in_len[k];
    }
    call.out = next;
    call.out_len = (int32_t)out_len;
    next += (int32_t)out_len;
    call.idata = std::move(idata);

    const Kernel* kernel = find_kernel(opcode);
    if (kernel == nullptr || !bind_call(call))
      fail(e.name + ": graph kernel is unavailable", e.raw);
    call.scratch_len = (int32_t)kernel_call_scratch(
        kernel->scratch_size, opcode, call.variant, call.n_in, call.in_len,
        call.out_len, call.idata.data(), (int64_t)call.idata.size(), nullptr);
    call.scratch = next;
    next += call.scratch_len;
    std::vector<T> registers((size_t)next, T(0.0));
    for (size_t k = 0; k < inputs.size(); ++k)
      std::copy(inputs[k].begin(), inputs[k].end(),
                registers.begin() + call.in[k]);
    if constexpr (std::is_same_v<T, double>) {
      run_call(call, registers.data());
    } else {
      run_call_var(call, registers.data());
    }
    return {registers.begin() + call.out,
            registers.begin() + call.out + out_len};
  }

  // A registered real-result builtin executes through the same graph kernel
  // every lowering backend dispatches to, so a registry entry plus a kernel
  // is complete interpreter support; the named branches in eval_fun
  // (comparisons, scalar unaries, a few special forms) bypass it. The
  // interpreter stores every container column-major, arrays included, so unlike
  // the graph layout there is no storage-order idata: an integer array and a
  // real matrix already pair element for element.
  Value builtin_kernel_eval(const mir::Expr& e, const BuiltinSpec& spec,
                            std::vector<Value> values) {
    BuiltinLayout layout;
    try {
      std::vector<BuiltinArgumentShape> shapes;
      shapes.reserve(values.size());
      for (size_t k = 0; k < values.size(); ++k)
        shapes.push_back(function_argument_shape(e.args[k], values[k]));
      layout = builtin_layout(spec, shapes, e.name, interpreter_autodiff(e));
    } catch (const std::invalid_argument& error) {
      fail_builtin(e.name, error, e.raw);
    }
    std::vector<std::vector<T>> inputs;
    inputs.reserve(values.size());
    uint8_t activity = 0;
    for (size_t k = 0; k < values.size(); ++k) {
      Value& v = values[k];
      if (v.is_int && v.r.size() != v.i.size()) {
        v.r.clear();
        v.r.reserve(v.i.size());
        for (int value : v.i) v.r.push_back(T((double)value));
      }
      inputs.push_back(std::move(v.r));
      if constexpr (!std::is_same_v<T, double>) {
        if (!e.args[k].data_only) activity |= (uint8_t)(1u << k);
      }
    }
    activity &= spec.activity_mask;
    uint8_t variant =
        spec.opcode == OP_POW
            ? mir::pow_zero_base_law(e.args[0], e.args[1], !e.args[1].data_only)
            : 0;
    if ((!std::is_same_v<T, double> || model_types_) &&
        spec.opcode == OP_VARIANCE && e.args[0].unsized.depth == 1 &&
        !e.args[0].data_only)
      variant = kVarianceOfVarArray;
    Value o;
    std::vector<int> idata;
    if (layout.groups >= 0)
      idata = {static_cast<int>(layout.groups),
               static_cast<int>(layout.group_width), 1};
    o.r = run_kernel_call(e, spec.opcode, variant, activity, std::move(idata),
                          std::move(inputs), layout.lanes);
    if (spec.shape == BuiltinShapePolicy::Reduction) return o;
    o.dims = values[layout.result_argument].dims;
    if (spec.shape == BuiltinShapePolicy::WholeValue && o.dims.empty())
      o.dims = {(int64_t)o.r.size()};
    if (spec.arity == 2) {
      if (builtin_argument_is_integer(spec, 0) !=
          builtin_argument_is_integer(spec, 1)) {
        // Only falling_factorial and rising_factorial have an int,int
        // overload that answers int; everywhere else two int arguments
        // still make a real, so stanc's own result type decides.
        if (mir::is_unsized(e, mir::UnsizedLeaf::Int) && o.r.size() == 1) {
          o.is_int = true;
          o.i = {(int)val(o.r[0])};
        }
      } else if (values[0].is_int && values[1].is_int &&
                 values[0].i.size() == 1 && values[1].i.size() == 1) {
        // Two int scalars keep an int mirror, the rule the operator
        // branches apply.
        o.is_int = true;
        o.i = {(int)val(o.r[0])};
      }
    }
    return o;
  }

  // A registered constructor folds its data scalar arguments through the
  // shared Stan Math evaluator, so extents, spacing rules, and domain errors
  // are CmdStan's own. Arguments read as values: the underlying Stan Math
  // builders take doubles, so there is no gradient to carry.
  Value constructor_eval(const mir::Expr& e, const BuiltinSpec& spec) {
    std::vector<double> arguments;
    arguments.reserve(e.args.size());
    for (const mir::Expr& argument : e.args) {
      const Value v = eval(argument);
      if (v.r.size() != 1) fail(e.name + ": argument must be a scalar", e.raw);
      arguments.push_back(val(v.r[0]));
    }
    ConstructorValue built;
    try {
      built = evaluate_constructor_builtin(spec, arguments);
    } catch (const std::domain_error&) {
      // Stan Math's own validation (a negative extent, an out-of-range
      // index): exactly the rejection CmdStan throws, so pass it through.
      throw;
    } catch (const std::invalid_argument& error) {
      fail_builtin(e.name, error, e.raw);
    }
    Value o;
    o.dims = built.dimensions;
    o.r.reserve(built.values.size());
    for (const double value : built.values) o.r.push_back(T(value));
    if (spec.result == FunctionArgumentKind::Integer) {
      o.is_int = true;
      o.i = std::move(built.integers);
    }
    return o;
  }

  // A registered paired reduction folds two equal-length containers (or one,
  // paired with itself) to a scalar through the dot kernel; squared_distance
  // subtracts first, the same two kernels the graph emits.
  Value paired_reduction_eval(const mir::Expr& e, const BuiltinSpec& spec) {
    Value a = eval(e.args[0]);
    Value b = spec.arity == 2 ? eval(e.args[1]) : a;
    {
      std::vector<BuiltinArgumentShape> shapes;
      try {
        shapes.push_back(function_argument_shape(e.args[0], a));
        if (spec.arity == 2)
          shapes.push_back(function_argument_shape(e.args[1], b));
        (void)builtin_layout(spec, shapes, e.name, interpreter_autodiff(e));
      } catch (const std::invalid_argument& error) {
        fail_builtin(e.name, error, e.raw);
      }
    }
    uint8_t activity = 0;
    if constexpr (!std::is_same_v<T, double>) {
      if (spec.arity == 2 && !spec.difference) {
        if (!e.args[0].data_only) activity |= 0x1;
        if (!e.args[1].data_only) activity |= 0x2;
      } else {
        for (const mir::Expr& argument : e.args)
          if (!argument.data_only) activity = 0x3;
      }
    }
    std::vector<T> lhs = a.r;
    std::vector<T> rhs = spec.arity == 2 ? b.r : a.r;
    if (spec.difference) {
      for (size_t i = 0; i < lhs.size(); ++i) lhs[i] = lhs[i] - rhs[i];
      rhs = lhs;
    }
    std::vector<std::vector<T>> inputs;
    inputs.push_back(std::move(lhs));
    inputs.push_back(std::move(rhs));
    Value o;
    o.r = run_kernel_call(e, OP_DOT, 0, activity, {}, std::move(inputs), 1);
    return o;
  }

  // A registered grouped reduction folds each column or row through the
  // shared grouped dot kernel: the same in-order accumulation the AoS
  // reverse-mode overloads perform, and the same kernel every other backend
  // dispatches to, so all three agree bitwise by construction.
  Value grouped_dot_eval(const mir::Expr& e, const BuiltinSpec& spec) {
    Value a = eval(e.args[0]);
    Value b = spec.arity == 2 ? eval(e.args[1]) : a;
    BuiltinGroupedDotMap map;
    try {
      map = builtin_grouped_dot_map(
          spec, function_argument_shape(e.args[0], a),
          function_argument_shape(e.args[spec.arity == 2 ? 1 : 0], b));
    } catch (const std::invalid_argument& error) {
      fail_builtin(e.name, error, e.raw);
    }
    uint8_t activity = 0;
    if constexpr (!std::is_same_v<T, double>) {
      if (spec.arity == 2) {
        if (!e.args[0].data_only) activity |= 0x1;
        if (!e.args[1].data_only) activity |= 0x2;
      } else if (!e.args[0].data_only) {
        activity = 0x3;
      }
    }
    std::vector<std::vector<T>> inputs;
    inputs.push_back(a.r);
    inputs.push_back(spec.arity == 2 ? std::move(b.r) : std::move(a.r));
    Value o;
    o.r = run_kernel_call(e, spec.opcode, 0, activity,
                          {(int)map.groups, (int)map.width,
                           (int)map.group_stride, (int)map.cell_stride},
                          std::move(inputs), map.groups);
    o.dims = {map.groups};
    return o;
  }

  // A registered matrix operation executes the same dedicated kernel every
  // other backend dispatches to. The active variant bit is per context: the
  // double interpreter serves the prim instantiations (write_array,
  // prepare_data) and the var interpreter the reverse-mode ones, which is
  // the distinction the kernels' variant conventions encode.
  Value matrix_op_eval(const mir::Expr& e, const BuiltinSpec& spec,
                       BuiltinMatrixMap* map_out = nullptr) {
    std::vector<Value> values;
    values.reserve(e.args.size());
    for (const mir::Expr& argument : e.args) values.push_back(eval(argument));
    BuiltinMatrixMap map;
    try {
      std::vector<BuiltinArgumentShape> shapes;
      shapes.reserve(values.size());
      for (size_t k = 0; k < values.size(); ++k)
        shapes.push_back(function_argument_shape(e.args[k], values[k]));
      map = builtin_matrix_map(spec, shapes);
    } catch (const std::invalid_argument& error) {
      fail_builtin(e.name, error, e.raw);
    }
    uint8_t activity = 0;
    bool active = false;
    if constexpr (!std::is_same_v<T, double>) {
      for (size_t k = 0; k < e.args.size(); ++k)
        if (!e.args[k].data_only) {
          activity |= (uint8_t)(1u << k);
          active = true;
        }
    }
    activity &= spec.activity_mask;
    std::vector<std::vector<T>> inputs;
    inputs.reserve(values.size());
    for (size_t k = 0; k < values.size(); ++k) {
      Value& value = values[k];
      if (e.args[k].unsized.depth != 0 && value.dims.size() > 1)
        inputs.push_back(graph_container_order(value.r, value.dims,
                                               e.args[k].unsized.depth));
      else
        inputs.push_back(std::move(value.r));
    }
    std::vector<int> idata;
    idata.reserve(map.idata.size());
    for (const int64_t value : map.idata) idata.push_back((int)value);
    Value o;
    o.r = run_kernel_call(
        e, spec.opcode,
        (uint8_t)(map.variant | (active ? map.active_variant : 0u)), activity,
        std::move(idata), std::move(inputs), map.result.storage_size);
    if (map.result.container != FunctionContainerKind::Scalar)
      o.dims = map.result.dimensions;
    if (map_out) *map_out = std::move(map);
    return o;
  }

  // The values a library function returning a tuple gives a MultiAssign:
  // csr_extract's three, or a decomposition's results sliced out of the one
  // kernel call that computes them together.
  std::vector<Value> library_values(const mir::Expr& e) {
    std::vector<Value> out;
    if (e.name == "csr_extract" && e.args.size() == 1) {
      Value a = eval(e.args[0]);
      if (a.dims.size() != 2)
        fail("csr_extract: argument must be a matrix", e.raw);
      const int64_t rows = a.dims[0];
      Eigen::MatrixXd matrix(rows, a.dims[1]);
      for (int64_t k = 0; k < (int64_t)a.r.size(); ++k)
        matrix.data()[k] = val(a.r[(size_t)k]);
      const auto [w, v, u] = stan::math::csr_extract(matrix);
      // The weights are the nonzero entries row by row; read them from the
      // argument itself so they keep its scalar type.
      Value weights;
      for (int64_t row = 0; row < rows; ++row)
        for (int k = u[(size_t)row] - 1; k < u[(size_t)row + 1] - 1; ++k)
          weights.r.push_back(a.r[(size_t)((v[(size_t)k] - 1) * rows + row)]);
      weights.dims = {(int64_t)w.size()};
      out.push_back(std::move(weights));
      for (const std::vector<int>* indices : {&v, &u}) {
        Value ints;
        ints.is_int = true;
        ints.i.assign(indices->begin(), indices->end());
        for (const int x : *indices) ints.r.push_back(T((double)x));
        ints.dims = {(int64_t)indices->size()};
        out.push_back(std::move(ints));
      }
      return out;
    }
    const BuiltinSpec* spec = shaped_builtin_spec(e.name, e.args.size(),
                                                  BuiltinShapePolicy::MatrixOp);
    if (spec == nullptr)
      fail(e.name + ", which returns a tuple, is not supported yet", e.raw);
    BuiltinMatrixMap map;
    const Value packed = matrix_op_eval(e, *spec, &map);
    size_t offset = 0;
    for (const BuiltinArgumentShape& part : map.parts) {
      Value v;
      v.r.assign(
          packed.r.begin() + (std::ptrdiff_t)offset,
          packed.r.begin() + (std::ptrdiff_t)(offset + part.storage_size));
      v.dims = part.dimensions;
      offset += (size_t)part.storage_size;
      out.push_back(std::move(v));
    }
    return out;
  }

  const std::map<std::string, const mir::FunDef*>& funs_;
  std::string where_;
  bool native_extrema_ = false;
  T* target_sink_ = nullptr;
  T* jacobian_sink_ = nullptr;
  double* magnitude_sink_ = nullptr;
  MirHooks hooks_;
  std::map<std::string, Value> env_;
  Value returned_;
  // What a function with several results returned, one value each.
  std::vector<Value> returned_values_;
  const std::map<std::string, Value>* parent_ = nullptr;
  std::map<std::string, std::vector<int64_t>> decl_dims_;

  struct AssignShape {
    AssignLeaf leaf = AssignLeaf::None;
    size_t array_levels = 0;
  };
  std::map<std::string, AssignShape> assign_shape_;

  static AssignLeaf assign_leaf(const std::string& base) {
    if (base == "SInt" || base == "SReal") return AssignLeaf::Scalar;
    if (base == "SVector") return AssignLeaf::Vector;
    if (base == "SRowVector") return AssignLeaf::RowVector;
    if (base == "SMatrix") return AssignLeaf::Matrix;
    return AssignLeaf::None;
  }

  static AssignShape assign_shape(const mir::SizedType& t) {
    AssignShape shape;
    if (t.unsized.leaf != mir::UnsizedLeaf::Unknown) return shape;
    const bool array = t.base == "SArray";
    const AssignLeaf leaf = assign_leaf(array ? t.elem_base : t.base);
    const size_t rank = leaf == AssignLeaf::Matrix   ? 2
                        : leaf == AssignLeaf::Scalar ? 0
                                                     : 1;
    if (leaf == AssignLeaf::None || (!array && leaf == AssignLeaf::Scalar) ||
        t.dims.size() < rank || (array && t.dims.size() == rank))
      return shape;
    shape.leaf = leaf;
    shape.array_levels = t.dims.size() - rank;
    return shape;
  }

  bool interpreter_autodiff(const mir::Expr& call) const {
    return (!std::is_same_v<T, double> || model_types_) &&
           mir::any_argument_active(call);
  }

  bool assigns_to_array(const std::string& name) const {
    const auto it = assign_shape_.find(name);
    return it != assign_shape_.end() && it->second.array_levels > 0;
  }

  // The out-of-range message Stan Math gives a single index into dimension
  // `dim` of the sized variable `name`, or `fallback` for other containers.
  std::string uni_assign_error(const std::string& name, size_t dim, long index,
                               int64_t extent,
                               const std::string& fallback) const {
    const auto it = assign_shape_.find(name);
    if (it == assign_shape_.end()) return fallback;
    if (dim < it->second.array_levels)
      return index_out_of_range_message("array[uni,...] assign", extent, index);
    if (it->second.leaf == AssignLeaf::Vector ||
        it->second.leaf == AssignLeaf::RowVector)
      return index_out_of_range_message("vector[uni] assign", extent, index);
    return fallback;
  }

  // The first index of a write into an array that selects more than one
  // element, checked in Stan Math's order: its selection size against the
  // right-hand side's outer size, then each selected position against the
  // extent.
  void select_leading_array(const std::string& name, const mir::Expr& index,
                            int64_t extent, const Value& rhs,
                            std::vector<int64_t>& selected,
                            const std::string& raw) {
    long first = 1;
    int64_t count = extent;
    std::vector<int> listed;
    if (index.kind == mir::Expr::IndexBetween ||
        index.kind == mir::Expr::IndexUpfrom) {
      // The nominal size, negative for `lo:` past extent + 1; the
      // positions are checked below, after the size.
      const RangeSelection range = resolve_range_selector(
          SelectorSite::Array, extent, as_int(index.args[0]),
          index.kind == mir::Expr::IndexBetween
              ? std::optional<int64_t>(as_int(index.args[1]))
              : std::nullopt);
      first = static_cast<long>(range.first);
      count = range.count;
    } else if (index.kind == mir::Expr::IndexMulti) {
      const Value positions = eval(index.args[0]);
      if (!positions.is_int)
        fail("multi-index assignment needs an int index array", raw);
      listed = positions.i;
      count = static_cast<int64_t>(listed.size());
    }
    const int64_t given = rhs.dims.empty() ? static_cast<int64_t>(rhs.r.size())
                                           : rhs.dims.front();
    if (count != given) {
      const bool empty_range =
          count == 0 && index.kind == mir::Expr::IndexBetween;
      reject(MessageError::InvalidArgument,
             std::string(empty_range ? "array[negative_min_max, ...] assign"
                                     : "array[multi, ...] assign") +
                 ": assigning variable " + name + " (" + std::to_string(count) +
                 ") and right hand side" + (empty_range ? "" : " size") + " (" +
                 std::to_string(given) + ") must match in size",
             raw);
    }
    selected.reserve(static_cast<size_t>(count));
    for (int64_t k = 0; k < count; ++k) {
      const long position = index.kind == mir::Expr::IndexMulti
                                ? listed[static_cast<size_t>(k)]
                                : static_cast<long>(first + k);
      if (position < 1 || position > extent)
        reject(MessageError::OutOfRange,
               index_out_of_range_message("array[multi, ...] assign", extent,
                                          position),
               raw);
      selected.push_back(position - 1);
    }
  }

  void check_assign_size(const std::string& name,
                         const std::vector<int64_t>& dst, const Value& v) {
    const auto it = assign_shape_.find(name);
    if (it == assign_shape_.end()) return;
    const AssignShape& shape = it->second;
    // A vector's own length is its element count, whatever dims it carries.
    std::vector<int64_t> src = v.dims;
    const int64_t count =
        static_cast<int64_t>(std::max(v.r.size(), v.i.size()));
    if (src.empty() ||
        (shape.array_levels == 0 && (shape.leaf == AssignLeaf::Vector ||
                                     shape.leaf == AssignLeaf::RowVector)))
      src = {count};
    const std::string message =
        assign_size_mismatch(name, shape.leaf, shape.array_levels, dst, src);
    if (!message.empty()) throw std::invalid_argument(message);
  }

  // An assignment to the element that the first prefix_len indices of an
  // array pick: x[i] = y, or x[i, :, :] = y with a `:` for every remaining
  // dimension (omni).
  void check_prefix_assign_size(const std::string& name, size_t prefix_len,
                                bool omni, const std::vector<int64_t>& dst,
                                const Value& v) {
    const auto it = assign_shape_.find(name);
    if (it == assign_shape_.end() || prefix_len > it->second.array_levels)
      return;
    const AssignShape& shape = it->second;
    const size_t levels = shape.array_levels - prefix_len;
    const std::vector<int64_t> rest(dst.begin() + prefix_len, dst.end());
    std::vector<int64_t> src = v.dims;
    if (src.empty() || (levels == 0 && (shape.leaf == AssignLeaf::Vector ||
                                        shape.leaf == AssignLeaf::RowVector)))
      src = {static_cast<int64_t>(std::max(v.r.size(), v.i.size()))};
    const std::string message =
        !omni ? assign_size_mismatch(name, shape.leaf, levels, rest, src)
        : levels == 0 ? omni_assign_size_mismatch(name, shape.leaf, rest, src)
                      : "";
    if (!message.empty()) throw std::invalid_argument(message);
  }

  int udf_depth_ = 0;
  bool propto_ctx_ = true;
  bool refuse_propto_ = false;
  bool model_types_ = false;
  // Inside a runtime/stdlib function: fatal_error() there is Stan Math's
  // std::invalid_argument (stdlib_mir.hpp), and the stdlib intrinsics are
  // defined.
  bool stdlib_ = false;
  // any_empty() in the stdlib call being evaluated.
  bool stdlib_any_empty_ = false;
  bool propto(const mir::Expr& e) const {
    const bool on = e.fn_propto && propto_ctx_;
    if (on && refuse_propto_)
      fail(e.name +
               ": the terms propto drops depend on autodiff types that "
               "compile-time evaluation does not know",
           e.raw);
    return on;
  }
  // CmdStan instantiates a user function body with the actual argument
  // types: a formal is a var when its actual is, and a local not declared
  // data is a var when any real actual is. Empty outside a function body,
  // where the MIR adlevel of a variable is its C++ type.
  struct CallTypes {
    std::map<std::string, bool> formals;
    bool locals = true;
  };
  std::optional<CallTypes> call_types_;
  bool autodiff(const mir::Expr& e) const {
    if (std::is_same_v<T, double> && !model_types_) return false;
    const bool locals = !call_types_ || call_types_->locals;
    return mir::instantiated_autodiff(e, locals, [&](const mir::Expr& v) {
      if (!call_types_) return true;
      const auto formal = call_types_->formals.find(v.name);
      return formal != call_types_->formals.end() ? formal->second : locals;
    });
  }
  void bind_argument_types(const mir::FunDef& f,
                           const std::vector<bool>* autodiff) {
    call_types_ = CallTypes{};
    if (autodiff == nullptr) return;
    call_types_->locals = false;
    for (size_t k = 0; k < f.arg_names.size() && k < autodiff->size(); ++k) {
      const bool real = k >= f.arg_views.size() ||
                        f.arg_views[k].leaf != mir::UnsizedLeaf::Int;
      const bool active = real && (*autodiff)[k];
      call_types_->formals[f.arg_names[k]] = active;
      call_types_->locals = call_types_->locals || active;
    }
  }
  bool probe_ = false;
  mutable bool probe_failed_ = false;

  [[noreturn]] void fail(const std::string& msg,
                         const std::string& raw = "") const {
    throw CompileError(msg + (raw.empty() ? "" : " | in: " + raw));
  }
  [[noreturn]] void reject(MessageError error, const std::string& msg,
                           const std::string& raw = "") const {
    throw StanMathCompileError(error,
                               msg + (raw.empty() ? "" : " | in: " + raw));
  }
  [[noreturn]] void fail_builtin(const std::string& function,
                                 const std::exception& error,
                                 const std::string& raw) const {
    if (dynamic_cast<const StanMathError*>(&error))
      reject(MessageError::InvalidArgument,
             builtin_error_message(function, error), raw);
    // A Stan Math check (check_size_match, ...) that the resolver ran
    // names the function itself ("append_col: rows of A ...",
    // "to_matrix(matrix): ..."): CmdStan raises it as is when the
    // statement runs, as the compiled program does.
    const std::string what = error.what();
    if (what.size() > function.size() &&
        what.compare(0, function.size(), function) == 0 &&
        (what[function.size()] == ':' || what[function.size()] == '('))
      reject(MessageError::InvalidArgument, what, raw);
    fail(builtin_error_message(function, error), raw);
  }

  // The .at() reads in eval_indexed would throw a bare
  // std::out_of_range("vector"); check first so an out-of-range index
  // names the index and the extent instead.
  void bounds(long i, int64_t n, const mir::Expr& e,
              const char* label = nullptr) const {
    if (i < 1 || i > n) {
      if (probe_) {
        probe_failed_ = true;
        return;
      }
      if (label)
        reject(MessageError::OutOfRange,
               index_out_of_range_message(label, n, i), e.raw);
      fail("index " + std::to_string(i) + " out of bounds for size " +
               std::to_string(n),
           e.raw);
    }
  }

  // Stan Math's label for a single index at dimension `dim` of the read
  // `e`, which carries `indices` indices.
  static const char* uni_read_label(const mir::Expr& e, size_t dim,
                                    size_t indices) {
    const mir::UnsizedView& base = e.args[0].unsized;
    if (dim < base.depth) return "array[uni, ...] index";
    switch (base.leaf) {
      case mir::UnsizedLeaf::Vector:
      case mir::UnsizedLeaf::RowVector:
        return "vector[uni] indexing";
      case mir::UnsizedLeaf::Matrix:
        if (indices < base.depth + 2) return "matrix[uni] indexing";
        return dim == base.depth ? "matrix[uni,uni] row indexing"
                                 : "matrix[uni,uni] column indexing";
      default:
        return "array[uni, ...] index";
    }
  }

  // Stan Math's label for a multi-index selector at dimension `dim` of the
  // read `e`. Null where the container is a matrix and the generic message
  // stays.
  static const char* multi_read_label(const mir::Expr& e, size_t dim) {
    const mir::UnsizedView& base = e.args[0].unsized;
    if (dim < base.depth || base.leaf == mir::UnsizedLeaf::Unknown ||
        base.leaf == mir::UnsizedLeaf::Int ||
        base.leaf == mir::UnsizedLeaf::Real)
      return "array[..., ...] index";
    if (base.leaf == mir::UnsizedLeaf::Matrix) return nullptr;
    return "vector[multi] indexing";
  }

  // The site of dimension `dim` of the read `e`, for Stan's range rules.
  static SelectorSite read_site(const mir::Expr& e, size_t dim) {
    const mir::UnsizedView& base = e.args[0].unsized;
    if (dim < base.depth) return SelectorSite::Array;
    if (base.leaf == mir::UnsizedLeaf::Vector ||
        base.leaf == mir::UnsizedLeaf::RowVector)
      return SelectorSite::Vector;
    if (base.leaf == mir::UnsizedLeaf::Matrix)
      return dim == base.depth ? SelectorSite::MatrixRow
                               : SelectorSite::MatrixColumn;
    return SelectorSite::Array;
  }

  // The site of dimension `dim` of the assigned variable `name`, when its
  // declared shape is known.
  std::optional<SelectorSite> assign_site(const std::string& name,
                                          size_t dim) const {
    const auto it = assign_shape_.find(name);
    if (it == assign_shape_.end() || it->second.leaf == AssignLeaf::None)
      return std::nullopt;
    return selector_site(dim, it->second.array_levels,
                         it->second.leaf == AssignLeaf::Matrix);
  }

  // A `lo:hi` or `lo:` selector over `extent` positions, resolved by Stan's
  // rule for `site` and raising Stan's error. In a probe, an error marks
  // the probe failed and returns an empty selection.
  RangeSelection range_selection(const mir::Expr& index, int64_t extent,
                                 SelectorSite site, bool assign,
                                 const std::string& raw) {
    const bool upfrom = index.kind == mir::Expr::IndexUpfrom;
    const RangeSelection selection = resolve_range_selector(
        site, extent, as_int(index.args[0]),
        upfrom ? std::nullopt : std::optional<int64_t>(as_int(index.args[1])));
    if (selection.ok()) return selection;
    if (probe_) {
      probe_failed_ = true;
      return RangeSelection{};
    }
    const RangeSelectorError error =
        range_selector_error(selection, site, upfrom, assign, extent);
    reject(error.out_of_range ? MessageError::OutOfRange : MessageError::Domain,
           error.message, raw);
  }

  static double val(const T& x) { return stan::math::value_of(x); }

  static bool check_scalar_type(const mir::Expr& e) {
    return e.unsized.depth == 0 && (e.unsized.leaf == mir::UnsizedLeaf::Int ||
                                    e.unsized.leaf == mir::UnsizedLeaf::Real);
  }

  static bool check_container_type(const mir::Expr& e) {
    if (e.unsized.leaf == mir::UnsizedLeaf::Unknown ||
        e.unsized.leaf == mir::UnsizedLeaf::Complex)
      return false;
    return e.unsized.depth != 0 || e.unsized.leaf == mir::UnsizedLeaf::Vector ||
           e.unsized.leaf == mir::UnsizedLeaf::RowVector ||
           e.unsized.leaf == mir::UnsizedLeaf::Matrix;
  }

  std::vector<int64_t> check_dims(const mir::Expr& e, const Value& v) const {
    // FnReadData is a sequential flat buffer, so its assignment erases a
    // declaration's dimensions in env_. The source DataMap still owns the
    // complete logical shape. Computed transformed-data values keep theirs.
    if (e.kind == mir::Expr::Var) {
      auto decl = decl_dims_.find(e.name);
      if (decl != decl_dims_.end()) return decl->second;
      if (const DataMap::Entry* d = data_lookup(e.name)) return d->dims;
    }
    return v.dims;
  }

  [[noreturn]] void check_shape_fail(const std::string& name) const {
    throw std::invalid_argument("constraint shapes do not match for " + name);
  }

  void exec_matching_dims(const mir::Stmt& st) {
    if (st.fn_args.size() != 5 || st.fn_args[0].kind != mir::Expr::LitStr ||
        st.fn_args[1].kind != mir::Expr::LitStr ||
        st.fn_args[3].kind != mir::Expr::LitStr)
      fail("malformed check_matching_dims", st.raw);
    const Value a = eval(st.fn_args[2]);
    const Value b = eval(st.fn_args[4]);
    const bool a_scalar = check_scalar_type(st.fn_args[2]);
    const bool b_scalar = check_scalar_type(st.fn_args[4]);
    const bool a_container = check_container_type(st.fn_args[2]);
    const bool b_container = check_container_type(st.fn_args[4]);
    if ((!a_scalar && !a_container) || (!b_scalar && !b_container))
      fail("unsupported check_matching_dims operand type", st.raw);
    const bool shapes_match =
        (a_scalar && b_scalar) ||
        (a_container && b_container &&
         st.fn_args[2].unsized.depth == st.fn_args[4].unsized.depth &&
         st.fn_args[2].unsized.leaf == st.fn_args[4].unsized.leaf &&
         check_dims(st.fn_args[2], a) == check_dims(st.fn_args[4], b) &&
         a.r.size() == b.r.size());
    if (!shapes_match) check_shape_fail(st.fn_args[1].lit_s);
  }

  // Execute stanc's generated declaration check once, at the statement's
  // original position. Stan Math spells these as negated comparisons so a
  // NaN in either operand rejects rather than slipping through.
  void exec_check(const mir::Stmt& st) {
    if (!st.check_transform) fail("malformed FnCheck", st.raw);
    const auto kind = st.check_transform->kind;
    if (mir::is_structured_check(kind)) {
      if (!st.check_transform->args.empty() || st.fn_args.size() != 1)
        fail("malformed structured FnCheck", st.raw);
      const Value y = eval(st.fn_args[0]);
      StructuredCheckSpec spec;
      spec.kind = kind;
      spec.storage = StructuredStorage::FirstIndexFast;
      spec.name =
          st.check_var_name.empty() ? st.fn_args[0].name : st.check_var_name;
      if (st.fn_args[0].unsized.leaf == mir::UnsizedLeaf::Vector)
        spec.leaf = StructuredLeaf::Vector;
      else if (st.fn_args[0].unsized.leaf == mir::UnsizedLeaf::Matrix)
        spec.leaf = StructuredLeaf::Matrix;
      else
        fail("structured FnCheck requires vector or matrix leaves", st.raw);
      spec.dims = check_dims(st.fn_args[0], y);
      const size_t leaf_rank = spec.leaf == StructuredLeaf::Matrix ? 2 : 1;
      if (spec.dims.size() != st.fn_args[0].unsized.depth + leaf_rank)
        fail("structured FnCheck dimensions do not match its type", st.raw);

      int64_t expected = 1;
      for (int64_t d : spec.dims) {
        if (d < 0 ||
            (d != 0 && expected > std::numeric_limits<int64_t>::max() / d))
          fail("invalid or overflowing structured FnCheck extent", st.raw);
        expected *= d;
      }
      if (expected != static_cast<int64_t>(y.r.size()))
        fail("structured FnCheck width does not match its dimensions", st.raw);

      if constexpr (std::is_same_v<T, double>) {
        check_structured_value(y.r.data(), expected, spec);
      } else {
        std::vector<double> values;
        values.reserve(y.r.size());
        for (const T& v : y.r) values.push_back(val(v));
        check_structured_value(values.data(), expected, spec);
      }
      return;
    }
    if (kind != mir::Transform::Lower && kind != mir::Transform::Upper)
      fail("unsupported FnCheck transform", st.raw);
    if (st.check_transform->args.size() != 1 || st.fn_args.size() != 2)
      fail("malformed FnCheck", st.raw);

    const Value y = eval(st.fn_args[0]);
    const Value bound = eval(st.fn_args[1]);
    const std::string& name =
        st.check_var_name.empty() ? st.fn_args[0].name : st.check_var_name;
    const bool y_scalar = check_scalar_type(st.fn_args[0]);
    const bool y_container = check_container_type(st.fn_args[0]);
    const bool b_scalar = check_scalar_type(st.fn_args[1]);
    const bool b_container = check_container_type(st.fn_args[1]);
    if ((!y_scalar && !y_container) || (!b_scalar && !b_container))
      fail("unsupported FnCheck operand type", st.raw);
    if (y_scalar && (y.r.size() != 1 || !b_scalar)) check_shape_fail(name);
    if (b_scalar && bound.r.size() != 1) check_shape_fail(name);
    if (y_container && b_container) {
      if (st.fn_args[0].unsized.depth != st.fn_args[1].unsized.depth ||
          st.fn_args[0].unsized.leaf != st.fn_args[1].unsized.leaf ||
          check_dims(st.fn_args[0], y) != check_dims(st.fn_args[1], bound) ||
          y.r.size() != bound.r.size())
        check_shape_fail(name);
    }
    std::vector<double> values, bounds;
    for (const T& v : y.r) values.push_back(val(v));
    for (const T& v : bound.r) bounds.push_back(val(v));
    check_bound_value(
        values.data(), static_cast<int64_t>(values.size()), bounds.data(),
        static_cast<int64_t>(bounds.size()), name,
        check_geometry(st.fn_args[0], check_dims(st.fn_args[0], y)),
        kind == mir::Transform::Lower);
  }

  static CheckGeometry check_geometry(const mir::Expr& e,
                                      std::vector<int64_t> dims) {
    CheckGeometry geometry;
    geometry.storage = StructuredStorage::FirstIndexFast;
    const mir::UnsizedView& type = e.unsized;
    const size_t leaf_extents = type.leaf == mir::UnsizedLeaf::Matrix      ? 2
                                : type.leaf == mir::UnsizedLeaf::Vector    ? 1
                                : type.leaf == mir::UnsizedLeaf::RowVector ? 1
                                                                           : 0;
    if (dims.size() != type.depth + leaf_extents) return geometry;
    geometry.leaf_rank = leaf_extents == 0 && !dims.empty() ? 1 : leaf_extents;
    geometry.dims = std::move(dims);
    return geometry;
  }

  static Value from_entry(const DataMap::Entry& d) {
    if constexpr (std::is_same_v<T, double>) {
      return d;
    } else {
      Value v;
      v.is_int = d.is_int;
      v.r.assign(d.r.begin(), d.r.end());
      v.i = d.i;
      v.dims = d.dims;
      return v;
    }
  }

  const DataMap::Entry* data_lookup(const std::string& name) const {
    return hooks_.data ? hooks_.data(name) : nullptr;
  }

  Value read_data(const std::string& name, const std::string& raw) {
    const DataMap::Entry* dp = data_lookup(name);
    if (!dp) fail("unknown data variable " + name, raw);
    return from_entry(*dp);
  }

  // FnReadData__(x, context__, "x") reads the named input whole into the
  // declared x, in the declared shape.
  void exec_read_data(const mir::Stmt& st) {
    if (st.fn_args.size() != 3 || st.fn_args[0].kind != mir::Expr::Var ||
        st.fn_args[2].kind != mir::Expr::LitStr)
      fail("malformed FnReadData", st.raw);
    const std::string& name = st.fn_args[0].name;
    Value e = read_data(st.fn_args[2].lit_s, st.raw);
    if (st.fn_args[0].unsized.leaf != mir::UnsizedLeaf::Int && e.is_int) {
      e.is_int = false;
      e.i.clear();
    }
    const auto dims = decl_dims_.find(name);
    if (dims != decl_dims_.end()) e.dims = dims->second;
    env_[name] = std::move(e);
  }

  // reduce_sum(f, sliced, grainsize, shared...) sums f over the terms of a
  // partition of `sliced`, and its contract is that the partition is
  // unobservable. Stan Math without STAN_THREADS takes that freedom to its
  // limit and makes exactly one call over the whole slice, returning zero
  // for an empty one (prim/functor/reduce_sum.hpp); stanli has no threading,
  // so both engines make that same single call. lower.cpp's
  // lower_reduce_sum is the graph-side half of this and carries the full
  // account.
  Value call_reduce_sum(const mir::Expr& e) {
    if (e.args.size() < 3)
      fail(
          "reduce_sum: expected a partial-sum function, a sliced argument, "
          "and a grainsize",
          e.raw);
    if (e.args[0].kind != mir::Expr::Var)
      fail("reduce_sum: the partial-sum argument is not a function name",
           e.raw);
    Value slice = eval(e.args[1]);
    const long grainsize = as_int(e.args[2]);
    std::vector<Value> shared;
    shared.reserve(e.args.size() - 3);
    for (size_t i = 3; i < e.args.size(); ++i)
      shared.push_back(eval(e.args[i]));
    // Even an empty slice evaluates every actual argument. Validation is
    // inside the Stan Math call, after those evaluations and their effects.
    stan::math::check_positive("reduce_sum", "grainsize", grainsize);
    const int64_t n =
        slice.dims.empty() ? (int64_t)slice.r.size() : slice.dims.front();
    Value sum;
    sum.r = {0.0};
    if (n == 0) return sum;

    const bool propto = e.args[0].fn_propto;
    const std::string& base = e.args[0].name;
    const std::vector<mir::UnsizedView> views =
        mir::reduce_sum_partial_views(e);
    const mir::FunDef* f = mir::find_function(funs_, e.args[0]);
    if (f == nullptr)
      fail("reduce_sum: unknown partial-sum function " + base, e.raw);
    if (f->arg_names.size() != views.size())
      fail("reduce_sum: " + base + " arity does not match the call", e.raw);

    // As in CmdStan, an `_lupdf` functor inherits the caller's normalization
    // and an `_lpdf` one forces the normalized density.
    MirInterp sub = function_scope(propto_ctx_ && propto);
    std::vector<bool> types(f->arg_names.size(), false);
    types[0] = autodiff(e.args[1]);
    for (size_t i = 3; i < e.args.size() && i < types.size(); ++i)
      types[i] = autodiff(e.args[i]);
    sub.bind_argument_types(*f, &types);
    sub.env_[f->arg_names[0]] = std::move(slice);
    Value start;
    start.is_int = true;
    start.i = {1};
    start.r = {1.0};
    if (n > std::numeric_limits<int32_t>::max())
      fail("reduce_sum: slice bound exceeds the Stan integer range", e.raw);
    Value end;
    end.is_int = true;
    end.i = {static_cast<int>(n)};
    end.r = {(double)n};
    sub.env_[f->arg_names[1]] = std::move(start);
    sub.env_[f->arg_names[2]] = std::move(end);
    for (size_t i = 3; i < e.args.size(); ++i)
      sub.env_[f->arg_names[i]] = std::move(shared[i - 3]);
    if (sub.exec_all(f->body) == Flow::Return) return std::move(sub.returned_);
    fail("reduce_sum: " + base + " returned no value", e.raw);
  }

  // Serial map_rect is structural, just like reduce_sum: each job is one
  // ordinary callback invocation and the vector results are concatenated.
  // Keeping it here gives transformed data, callback fallback, and
  // interpreted write_array the same definition.
  Value call_map_rect(const mir::Expr& e) {
    if (e.args.size() != 5 || e.args[0].kind != mir::Expr::Var)
      fail("map_rect: malformed call", e.raw);
    Value shared = eval(e.args[1]);
    Value jobs = eval(e.args[2]);
    Value real_data = eval(e.args[3]);
    Value int_data = eval(e.args[4]);
    if (jobs.dims.empty()) fail("map_rect: jobs are not an array", e.raw);
    const int64_t n = jobs.dims[0];
    if (n < 0 || (n && jobs.r.size() % (size_t)n != 0) ||
        (n && real_data.r.size() % (size_t)n != 0) ||
        (n && int_data.i.size() % (size_t)n != 0))
      fail("map_rect: job shapes disagree", e.raw);
    const int64_t job_width = n ? (int64_t)jobs.r.size() / n : 0;
    const int64_t real_width = n ? (int64_t)real_data.r.size() / n : 0;
    const int64_t int_width = n ? (int64_t)int_data.i.size() / n : 0;
    const std::vector<mir::UnsizedView> views{{0, mir::UnsizedLeaf::Vector},
                                              {0, mir::UnsizedLeaf::Vector},
                                              {1, mir::UnsizedLeaf::Real},
                                              {1, mir::UnsizedLeaf::Int}};
    const mir::FunDef* f = mir::find_function(funs_, e.args[0]);
    if (!f) fail("map_rect: unknown callback " + e.args[0].name, e.raw);
    Value result;
    for (int64_t job = 0; job < n; ++job) {
      Value job_arg, xr_arg, xi_arg;
      job_arg.dims = {job_width};
      xr_arg.dims = {real_width};
      xi_arg.dims = {int_width};
      xi_arg.is_int = true;
      for (int64_t k = 0; k < job_width; ++k)
        job_arg.r.push_back(jobs.r[(size_t)(job + k * n)]);
      for (int64_t k = 0; k < real_width; ++k)
        xr_arg.r.push_back(real_data.r[(size_t)(job + k * n)]);
      for (int64_t k = 0; k < int_width; ++k) {
        const int value = int_data.i[(size_t)(job + k * n)];
        xi_arg.i.push_back(value);
        xi_arg.r.push_back(T(value));
      }
      Value one = call(*f, {shared, job_arg, xr_arg, xi_arg});
      result.r.insert(result.r.end(), one.r.begin(), one.r.end());
    }
    result.dims = {(int64_t)result.r.size()};
    return result;
  }

  // unit_vector_constrain as Stan Math's var overload computes it, which
  // unlike the double one does not check the norm, for a double evaluation
  // that stands in for CmdStan's var one (set_model_types).
  static void unchecked_unit_vector(const TransformCall& tr, T* reg) {
    using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
    T lp = 0.0;
    for (int b = 0; b < tr.batch; ++b) {
      Eigen::Map<const Vec> y(reg + tr.in[0] + b * tr.inner_raw, tr.inner_raw);
      stan::math::check_nonzero_size("unit_vector", "y", y);
      const T SN = stan::math::dot_self(y);
      lp -= 0.5 * SN;
      for (int i = 0; i < tr.out_rows; ++i)
        reg[tr.out + b * tr.out_rows + i] = y(i) / stan::math::sqrt(SN);
    }
    reg[tr.jac] = lp;
  }

  // An empty scope for one user-function body: function bodies see their
  // arguments and nothing else.
  MirInterp function_scope(bool propto) {
    if (udf_depth_ > 64) fail("UDF recursion too deep");
    MirInterp sub(funs_, where_, hooks_);
    sub.native_extrema_ = native_extrema_;
    sub.target_sink_ = target_sink_;
    sub.jacobian_sink_ = jacobian_sink_;
    sub.magnitude_sink_ = magnitude_sink_;
    sub.udf_depth_ = udf_depth_ + 1;
    sub.propto_ctx_ = propto;
    sub.refuse_propto_ = refuse_propto_;
    sub.model_types_ = model_types_;
    sub.stdlib_ = stdlib_;
    return sub;
  }

  // The scope a user function call runs in, with its arguments bound.
  MirInterp udf_scope(const mir::Expr& e, const mir::FunDef*& f) {
    auto it = funs_.find(mir::function_key(e));
    if (it == funs_.end()) fail("unknown function " + e.name, e.raw);
    f = it->second;
    if (e.args.size() != f->arg_names.size()) fail(e.name + " arity mismatch");
    std::vector<bool> types;
    for (const mir::Expr& arg : e.args) types.push_back(autodiff(arg));
    MirInterp sub = function_scope(propto_ctx_ && mir::inherits_propto(e));
    sub.bind_argument_types(*f, &types);
    for (size_t i = 0; i < e.args.size(); ++i)
      sub.env_[f->arg_names[i]] = eval(e.args[i]);
    return sub;
  }

  Value call_udf(const mir::Expr& e) {
    if (std::optional<std::vector<Value>> out = udf_vjp(e)) {
      if (out->size() != 1) fail(e.name + " returned no value", e.raw);
      return std::move(out->front());
    }
    const mir::FunDef* f = nullptr;
    MirInterp sub = udf_scope(e, f);
    if (sub.exec_all(f->body) == Flow::Return) return std::move(sub.returned_);
    return Value{};
  }

  // A call of a user function with @vjp, through its pullback (vjp_eval);
  // nothing where that does not apply.
  std::optional<std::vector<Value>> udf_vjp(const mir::Expr& e) {
    if constexpr (!std::is_same_v<T, stan::math::var>) {
      return std::nullopt;
    } else {
      const auto it = funs_.find(mir::function_key(e));
      if (it == funs_.end() || it->second->vjp_fn() == nullptr) return {};
      const mir::FunDef& f = *it->second;
      if (e.args.size() != f.arg_names.size()) fail(e.name + " arity mismatch");
      std::vector<Value> values;
      std::vector<bool> types;
      for (const mir::Expr& arg : e.args) {
        values.push_back(eval(arg));
        types.push_back(autodiff(arg));
      }
      return vjp_eval(f, values, types, propto_ctx_ && mir::inherits_propto(e));
    }
  }

  // A call of a function with several results: one value per result.
  std::vector<Value> call_udf_values(const mir::Expr& e) {
    if (std::optional<std::vector<Value>> out = udf_vjp(e)) {
      if (out->size() != funs_.at(mir::function_key(e))->results.size())
        fail(e.name + " returned no values", e.raw);
      return std::move(*out);
    }
    const mir::FunDef* f = nullptr;
    MirInterp sub = udf_scope(e, f);
    if (sub.exec_all(f->body) != Flow::Return ||
        sub.returned_values_.size() != f->results.size())
      fail(e.name + " returned no values", e.raw);
    return std::move(sub.returned_values_);
  }

  Value eval_indexed(const mir::Expr& e) {
    Value r;
    // Index a named value in place. Evaluating the base by value copies
    // the whole array per read, which is quadratic when a loop indexes
    // a large data array (60k-row models spent minutes here).
    const Value* base_ptr = nullptr;
    Value base_storage;
    if (e.args[0].kind == mir::Expr::Var) base_ptr = lookup(e.args[0].name);
    if (base_ptr == nullptr) {
      base_storage = eval(e.args[0]);
      base_ptr = &base_storage;
    }
    const Value& base = *base_ptr;
    if (e.args.size() == 1) return base;
    if (e.args.size() == 2 && e.args[1].kind == mir::Expr::IndexSingle &&
        base.dims.size() <= 1) {
      const long ix = as_int(e.args[1].args[0]);
      bounds(ix, (int64_t)base.r.size(), e, uni_read_label(e, 0, 1));
      if (probe_failed_) return r;
      r.is_int = base.is_int;
      if (base.is_int) r.i = {base.i.at(ix - 1)};
      r.r = {base.r.at(ix - 1)};
      return r;
    }
    // Row of a 2-D array (col-major storage), spelled either X[i] or
    // X[i, :].
    if (base.dims.size() == 2 &&
        ((e.args.size() == 2 && e.args[1].kind == mir::Expr::IndexSingle) ||
         (e.args.size() == 3 && e.args[1].kind == mir::Expr::IndexSingle &&
          e.args[2].kind == mir::Expr::IndexAll))) {
      const long i = as_int(e.args[1].args[0]);
      const int64_t R = base.dims[0], C = base.dims[1];
      bounds(i, R, e, uni_read_label(e, 0, 1));
      if (probe_failed_) return r;
      r.is_int = base.is_int;
      r.dims = {C};
      for (int64_t j = 0; j < C; ++j) {
        r.r.push_back(base.r.at(j * R + (i - 1)));
        if (base.is_int) r.i.push_back(base.i.at(j * R + (i - 1)));
      }
      return r;
    }
    if (e.args.size() == 2 && e.args[1].kind == mir::Expr::IndexAll)
      return base;
    // General all-Single N-D element access (col-major strides).
    if (e.args.size() == base.dims.size() + 1) {
      bool all_single = true;
      for (size_t k = 1; k < e.args.size(); ++k)
        if (e.args[k].kind != mir::Expr::IndexSingle) all_single = false;
      if (all_single) {
        int64_t flatpos = 0, stride = 1;
        for (size_t d = 0; d < base.dims.size(); ++d) {
          const long ixd = as_int(e.args[1 + d].args[0]);
          bounds(ixd, base.dims[d], e, uni_read_label(e, d, e.args.size() - 1));
          if (probe_failed_) return r;
          flatpos += (ixd - 1) * stride;
          stride *= base.dims[d];
        }
        r.is_int = base.is_int;
        if (base.is_int) r.i = {base.i.at(flatpos)};
        r.r = {base.r.at(flatpos)};
        return r;
      }
    }
    // Column slice X[:, j] on a matrix: contiguous in col-major.
    if (e.args.size() == 3 && e.args[1].kind == mir::Expr::IndexAll &&
        e.args[2].kind == mir::Expr::IndexSingle && base.dims.size() == 2) {
      const long j = as_int(e.args[2].args[0]);
      const int64_t R = base.dims[0];
      bounds(j, base.dims[1], e,
             e.args[0].unsized.leaf == mir::UnsizedLeaf::Matrix &&
                     e.args[0].unsized.depth == 0
                 ? "matrix[..., uni] column indexing"
                 : "array[uni, ...] index");
      if (probe_failed_) return r;
      r.is_int = base.is_int;
      r.dims = {R};
      r.r.assign(base.r.begin() + (j - 1) * R, base.r.begin() + j * R);
      if (base.is_int)
        r.i.assign(base.i.begin() + (j - 1) * R, base.i.begin() + j * R);
      return r;
    }
    // Leading-Single slice of an N-D entry: fix one or more leading array
    // dimensions and return the remaining container.  For example,
    // array[4, 5] matrix[2, 3] indexed as x[i, j] returns a 2x3 matrix.
    // Flat storage is Fortran (first index fastest), so after fixing q
    // dimensions the selected elements sit at offset + prefix_stride * t.
    const size_t n_indices = e.args.size() - 1;
    if (n_indices > 0 && n_indices < base.dims.size()) {
      bool all_single = true;
      for (size_t k = 1; k < e.args.size(); ++k)
        if (e.args[k].kind != mir::Expr::IndexSingle) all_single = false;
      if (all_single) {
        int64_t offset = 0, prefix_stride = 1;
        for (size_t d = 0; d < n_indices; ++d) {
          const long i = as_int(e.args[1 + d].args[0]);
          bounds(i, base.dims[d], e, uni_read_label(e, d, n_indices));
          if (probe_failed_) return r;
          offset += (i - 1) * prefix_stride;
          prefix_stride *= base.dims[d];
        }
        int64_t rest = 1;
        for (size_t d = n_indices; d < base.dims.size(); ++d)
          rest *= base.dims[d];
        r.is_int = base.is_int;
        r.dims.assign(base.dims.begin() + n_indices, base.dims.end());
        for (int64_t k = 0; k < rest; ++k) {
          r.r.push_back(base.r.at(offset + prefix_stride * k));
          if (base.is_int) r.i.push_back(base.i.at(offset + prefix_stride * k));
        }
        return r;
      }
    }
    // Gather v[idx] by an int-array index on a 1-D value.
    if (e.args.size() == 2 && e.args[1].kind == mir::Expr::IndexMulti &&
        base.dims.size() <= 1) {
      Value ix = eval(e.args[1].args[0]);
      const size_t n = std::max(ix.i.size(), ix.r.size());
      r.is_int = base.is_int;
      r.dims = {(int64_t)n};
      for (size_t k = 0; k < n; ++k) {
        const long p = k < ix.i.size() ? ix.i[k] : (long)val(ix.r.at(k));
        bounds(p, (int64_t)base.r.size(), e, multi_read_label(e, 0));
        if (probe_failed_) return r;
        r.r.push_back(base.r.at((size_t)(p - 1)));
        if (base.is_int) r.i.push_back(base.i.at((size_t)(p - 1)));
      }
      return r;
    }
    // Between subrange of a 1-D value: v[a:b].
    if (e.args.size() == 2 && e.args[1].kind == mir::Expr::IndexBetween &&
        base.dims.size() <= 1) {
      const RangeSelection range = range_selection(
          e.args[1], (int64_t)base.r.size(), read_site(e, 0), false, e.raw);
      if (probe_failed_) return r;
      r.is_int = base.is_int;
      r.dims = {range.count};
      for (int64_t k = range.first; k < range.first + range.count; ++k) {
        r.r.push_back(base.r.at(k - 1));
        if (base.is_int) r.i.push_back(base.i.at(k - 1));
      }
      return r;
    }
    // X[i, a:b] on a matrix / 2-D array: columns a..b of row i.
    if (e.args.size() == 3 && e.args[1].kind == mir::Expr::IndexSingle &&
        e.args[2].kind == mir::Expr::IndexBetween && base.dims.size() == 2) {
      const long i = as_int(e.args[1].args[0]);
      const int64_t R = base.dims[0];
      bounds(i, R, e);
      if (probe_failed_) return r;
      const RangeSelection range = range_selection(
          e.args[2], base.dims[1], read_site(e, 1), false, e.raw);
      if (probe_failed_) return r;
      r.is_int = base.is_int;
      r.dims = {range.count};
      for (int64_t j = range.first; j < range.first + range.count; ++j) {
        r.r.push_back(base.r.at((j - 1) * R + (i - 1)));
        if (base.is_int) r.i.push_back(base.i.at((j - 1) * R + (i - 1)));
      }
      return r;
    }
    // X[a:b, j] on a matrix / 2-D array: rows a..b of column j.
    if (e.args.size() == 3 && e.args[1].kind == mir::Expr::IndexBetween &&
        e.args[2].kind == mir::Expr::IndexSingle && base.dims.size() == 2) {
      const long j = as_int(e.args[2].args[0]);
      const int64_t R = base.dims[0];
      bounds(j, base.dims[1], e);
      if (probe_failed_) return r;
      // Stan selects a matrix column first and indexes it as a vector.
      const SelectorSite site = read_site(e, 0) == SelectorSite::MatrixRow
                                    ? SelectorSite::Vector
                                    : read_site(e, 0);
      const RangeSelection range =
          range_selection(e.args[1], R, site, false, e.raw);
      if (probe_failed_) return r;
      r.is_int = base.is_int;
      r.dims = {range.count};
      for (int64_t k = range.first; k < range.first + range.count; ++k) {
        r.r.push_back(base.r.at((j - 1) * R + (k - 1)));
        if (base.is_int) r.i.push_back(base.i.at((j - 1) * R + (k - 1)));
      }
      return r;
    }
    // General mixed N-D read. DataMap uses one first-index-fast layout for
    // arrays and Eigen leaves alike, so each index selects positions along
    // its corresponding physical dimension. Single drops that dimension;
    // the other index kinds preserve it, and omitted trailing indices keep
    // the complete suffix. Iterating the last source dimension outermost
    // emits the selected value in the same first-index-fast layout.
    if (n_indices > 0 && n_indices <= base.dims.size()) {
      std::vector<std::vector<int64_t>> selected(n_indices);
      std::vector<bool> drops(n_indices, false);
      bool supported = true;
      for (size_t d = 0; d < n_indices; ++d) {
        const int64_t extent = base.dims[d];
        const mir::Expr& index = e.args[1 + d];
        if (index.kind == mir::Expr::IndexSingle) {
          const long i = as_int(index.args[0]);
          bounds(i, extent, e);
          if (probe_failed_) return r;
          selected[d].push_back(i - 1);
          drops[d] = true;
        } else if (index.kind == mir::Expr::IndexAll) {
          selected[d].reserve(static_cast<size_t>(extent));
          for (int64_t i = 0; i < extent; ++i) selected[d].push_back(i);
        } else if (index.kind == mir::Expr::IndexMulti) {
          const Value positions = eval(index.args[0]);
          const size_t n = std::max(positions.i.size(), positions.r.size());
          selected[d].reserve(n);
          for (size_t k = 0; k < n; ++k) {
            const long i = k < positions.i.size()
                               ? positions.i[k]
                               : static_cast<long>(val(positions.r.at(k)));
            bounds(i, extent, e, multi_read_label(e, d));
            if (probe_failed_) return r;
            selected[d].push_back(i - 1);
          }
        } else if (index.kind == mir::Expr::IndexBetween ||
                   index.kind == mir::Expr::IndexUpfrom) {
          const RangeSelection range =
              range_selection(index, extent, read_site(e, d), false, e.raw);
          if (probe_failed_) return r;
          selected[d].reserve(static_cast<size_t>(range.count));
          for (int64_t k = 0; k < range.count; ++k)
            selected[d].push_back(range.first - 1 + k);
        } else {
          supported = false;
          break;
        }
      }
      if (supported) {
        // The shared index geometry over the interpreter's first-index-fast
        // storage; trailing axes keep their full extent inside the resolver.
        const BuiltinIndexMap map = builtin_index_map(
            base.dims, 0, selected, drops, SliceStorageOrder::FirstIndexFast);
        r.is_int = base.is_int;
        r.dims = map.dimensions;
        r.r.reserve(static_cast<size_t>(map.count));
        if (base.is_int) r.i.reserve(static_cast<size_t>(map.count));
        for (int64_t k = 0; k < map.count; ++k) {
          const int64_t cell = map.kind == BuiltinSliceMap::Kind::Contiguous
                                   ? map.offset + k
                               : map.kind == BuiltinSliceMap::Kind::Strided
                                   ? map.offset + k * map.stride
                                   : map.gather[static_cast<size_t>(k)];
          r.r.push_back(base.r.at(static_cast<size_t>(cell)));
          if (base.is_int) r.i.push_back(base.i.at(static_cast<size_t>(cell)));
        }
        return r;
      }
    }
    {
      std::string what =
          "unsupported index: dims=" + std::to_string(base.dims.size());
      for (size_t k = 1; k < e.args.size(); ++k)
        what += " [" + e.args[k].name + "]";
      fail(what, e.raw);
    }
  }

  Value eval_fun(const mir::Expr& e) {
    Value r;
    const FunctionSpec* registered = function_spec(e);
    const BuiltinSpec* builtin =
        registered != nullptr && registered->builtin() != nullptr
            ? registered->builtin()
            : nullptr;
    if (mir::stateful_intrinsic_kind(e)) {
      if constexpr (std::is_same_v<T, double>) {
        if (hooks_.fun && hooks_.fun(*this, e, &r)) return r;
      }
      fail("target() is unavailable in this context", e.raw);
    }
    if (const auto value = mir::nullary_constant(e)) {
      r.r = {T(*value)};
      return r;
    }
    if (e.fn_lib == mir::Expr::Lib::StanLib) {
      if (stdlib_ && stdlib_intrinsic(e.name)) return stdlib_intrinsic_eval(e);
      if (std::optional<Value> out = stdlib_call(e)) return std::move(*out);
    }
    if (e.fn_lib == mir::Expr::Lib::UserDefined) return call_udf(e);
    if (mir::is_reduce_sum(e)) return call_reduce_sum(e);
    if (e.name == "map_rect") return call_map_rect(e);
    const auto is_scalar = [](const Value& v) {
      return v.dims.empty() && v.r.size() == 1;
    };
    const auto broadcast_dims = [](const Value& a, const Value& b) {
      if (a.dims.empty() != b.dims.empty())
        return a.dims.empty() ? b.dims : a.dims;
      if (a.r.size() > b.r.size()) return a.dims;
      if (b.r.size() > a.r.size()) return b.dims;
      return a.dims.empty() ? b.dims : a.dims;
    };
    const auto broadcast_size = [&](const Value& a, const Value& b) {
      if (is_scalar(a)) return b.r.size();
      if (is_scalar(b)) return a.r.size();
      return a.r.size();
    };
    const auto shapes_match = [&](const Value& a, const Value& b) {
      return is_scalar(a) || is_scalar(b) ||
             (a.dims == b.dims && a.r.size() == b.r.size());
    };
    const auto resolve_registered =
        [&](std::initializer_list<std::reference_wrapper<const Value>> values) {
          if (builtin == nullptr)
            fail(e.name + ": missing builtin descriptor", e.raw);
          std::vector<BuiltinArgumentShape> shapes;
          shapes.reserve(values.size());
          try {
            size_t k = 0;
            for (const Value& value : values)
              shapes.push_back(function_argument_shape(e.args[k++], value));
            return builtin_layout(*builtin, shapes, e.name,
                                  interpreter_autodiff(e));
          } catch (const std::invalid_argument& error) {
            fail_builtin(e.name, error, e.raw);
          }
        };
    // Elementwise with scalar broadcasting; results of real math are real
    // even on int inputs, and binary int results stay int only when both
    // sides are int scalars.
    auto bin = [&](auto f) {
      Value a = eval(e.args[0]), b = eval(e.args[1]);
      Value o;
      size_t n;
      size_t result_argument;
      if (builtin != nullptr) {
        const BuiltinLayout layout = resolve_registered({a, b});
        n = (size_t)layout.lanes;
        result_argument = layout.result_argument;
      } else {
        if (!shapes_match(a, b)) fail(e.name + ": incompatible shapes", e.raw);
        n = broadcast_size(a, b);
        result_argument = is_scalar(a) && !is_scalar(b) ? 1 : 0;
      }
      o.r.resize(n);
      for (size_t i = 0; i < n; ++i)
        o.r[i] = f(a.r[a.r.size() == 1 ? 0 : i], b.r[b.r.size() == 1 ? 0 : i]);
      o.dims = result_argument == 0 ? a.dims : b.dims;
      if (a.is_int && b.is_int && a.i.size() == 1 && b.i.size() == 1) {
        o.is_int = true;
        o.i = {(int)val(f(T((double)a.i[0]), T((double)b.i[0])))};
      }
      return o;
    };
    auto un = [&](auto f) {
      Value a = eval(e.args[0]);
      if (builtin != nullptr) (void)resolve_registered({a});
      Value o;
      o.dims = a.dims;
      o.r.resize(a.r.size());
      for (size_t i = 0; i < a.r.size(); ++i) o.r[i] = f(a.r[i]);
      return o;
    };
    if (const BuiltinSpec* ordering =
            builtin != nullptr && builtin->ordering != BuiltinOrdering::None &&
                    builtin->result == FunctionArgumentKind::Integer
                ? builtin
                : nullptr) {
      const Value a = eval(e.args[0]);
      std::vector<double> values;
      if (a.is_int && !a.i.empty()) {
        values.assign(a.i.begin(), a.i.end());
      } else {
        values.reserve(a.r.size());
        for (const T& lane : a.r) values.push_back(val(lane));
      }
      const int position = ordering->ordering == BuiltinOrdering::Rank
                               ? (int)as_int(e.args[1])
                               : 0;
      Value o;
      o.is_int = true;
      o.i = evaluate_ordering_builtin(*ordering, values, position);
      o.r.reserve(o.i.size());
      for (const int value : o.i) o.r.push_back(T((double)value));
      if (ordering->ordering == BuiltinOrdering::SortAsc ||
          ordering->ordering == BuiltinOrdering::SortDesc)
        o.dims = a.dims;
      else if (ordering->ordering != BuiltinOrdering::Rank)
        o.dims = {(int64_t)o.i.size()};
      return o;
    }
    if (builtin != nullptr &&
        builtin->shape == BuiltinShapePolicy::Elementwise &&
        builtin->result == FunctionArgumentKind::Integer) {
      Value a = eval(e.args[0]);
      const auto restore_legacy_integer = [&](size_t index, Value* value) {
        const mir::Expr& source = e.args[index];
        const bool integer_type =
            source.unsized.leaf == mir::UnsizedLeaf::Int ||
            mir::is_unsized(source, mir::UnsizedLeaf::Int);
        if (!value->is_int && integer_type) {
          value->is_int = true;
          value->i.reserve(value->r.size());
          for (const T& lane : value->r)
            value->i.push_back((int)std::llround(val(lane)));
        }
      };
      restore_legacy_integer(0, &a);
      if (builtin->arity == 1 && !builtin_argument_is_integer(*builtin, 0)) {
        (void)resolve_registered({a});
        Value o;
        o.is_int = true;
        o.dims = a.dims;
        o.i.resize(a.r.size());
        o.r.resize(a.r.size());
        for (size_t i = 0; i < a.r.size(); ++i) {
          const int value =
              evaluate_real_to_integer_builtin(*builtin, val(a.r[i]));
          o.i[i] = value;
          o.r[i] = T((double)value);
        }
        return o;
      }
      if (!a.is_int) fail(e.name + ": expected integer arguments", e.raw);
      if (builtin->arity == 1) {
        (void)resolve_registered({a});
        Value o;
        o.is_int = true;
        o.dims = a.dims;
        o.i.resize(a.i.size());
        o.r.resize(a.i.size());
        for (size_t i = 0; i < a.i.size(); ++i) {
          const int value = evaluate_integer_unary_builtin(*builtin, a.i[i]);
          o.i[i] = value;
          o.r[i] = T((double)value);
        }
        return o;
      }
      Value b = eval(e.args[1]);
      restore_legacy_integer(1, &b);
      if (!b.is_int) fail(e.name + ": expected integer arguments", e.raw);
      const BuiltinLayout layout = resolve_registered({a, b});
      Value o;
      const size_t n = (size_t)layout.lanes;
      o.is_int = true;
      o.dims = layout.result_argument == 0 ? a.dims : b.dims;
      o.i.resize(n);
      o.r.resize(n);
      for (size_t i = 0; i < n; ++i) {
        const int value = evaluate_integer_binary_builtin(
            *builtin, a.i[a.i.size() == 1 ? 0 : i],
            b.i[b.i.size() == 1 ? 0 : i]);
        o.i[i] = value;
        o.r[i] = T((double)value);
      }
      return o;
    }
    // The comparison operators: compare values, answer 1.0 or 0.0, and
    // otherwise take bin's broadcasting and int-scalar rules unchanged.
    auto cmp = [&](auto f) {
      return bin([f](const T& x, const T& y) {
        return T(f(val(x), val(y)) ? 1.0 : 0.0);
      });
    };
    if ((e.name == "Plus__" || e.name == "Minus__") &&
        mir::is_unsized(e, mir::UnsizedLeaf::Int)) {
      const int x = (int)as_int(e.args[0]), y = (int)as_int(e.args[1]);
      const int q =
          int_arith(e.name == "Plus__" ? IntOp::Add : IntOp::Sub, x, y);
      r.is_int = true;
      r.i = {q};
      r.r = {T((double)q)};
      return r;
    }
    if (e.name == "Times__" || e.name == "multiply") {
      // Times on shaped operands is linear algebra, not elementwise; only
      // a scalar operand (either side) scales elementwise. The shared
      // product resolver owns the classification and the inner-dimension
      // check; interpreter values carry no orientation, so a one-axis
      // operand takes the orientation its position implies -- a row before
      // a matrix, a column after one, and the result type splits the
      // one-axis pair into outer product against dot product.
      Value a = eval(e.args[0]), b = eval(e.args[1]);
      const bool a_mat = a.dims.size() == 2, b_mat = b.dims.size() == 2;
      const bool outer_pair =
          !a_mat && !b_mat && mir::is_unsized(e, mir::UnsizedLeaf::Matrix);
      const bool inner_pair = !a_mat && !b_mat && (mir::language_scalar(e));
      if (!is_scalar(a) && !is_scalar(b) &&
          (a_mat || b_mat || outer_pair || inner_pair)) {
        using Kind = FunctionContainerKind;
        const auto oriented = [](const Value& v, Kind fallback) {
          return make_function_shape(
              FunctionArgumentKind::Real,
              v.dims.size() == 2 ? Kind::Matrix : fallback, Kind::Scalar,
              v.dims.size() == 2 ? v.dims
                                 : std::vector<int64_t>{(int64_t)v.r.size()},
              (int64_t)v.r.size());
        };
        BuiltinProductMap map;
        try {
          map = builtin_product_map(
              oriented(a, outer_pair ? Kind::Vector : Kind::RowVector),
              oriented(b, outer_pair ? Kind::RowVector : Kind::Vector));
        } catch (const std::invalid_argument& error) {
          fail_builtin(e.name, error, e.raw);
        }
        switch (map.kind) {
          case BuiltinProductMap::Kind::Gemm:
          case BuiltinProductMap::Kind::MatVec: {
            // Use Eigen's product evaluator, as the graph's MATVEC and GEMM
            // kernels and generated Stan do. A hand-written loop rounds
            // differently: Eigen fuses each multiply-add on arm64.
            // Storage is column-major, so a one-axis operand is a 1 x k row
            // before a matrix or a k x 1 column after one.
            using Mat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
            r.r.resize((size_t)(map.m * map.n));
            Eigen::Map<const Mat> am(a.r.data(), map.m, map.k);
            Eigen::Map<const Mat> bm(b.r.data(), map.k, map.n);
            Eigen::Map<Mat>(r.r.data(), map.m, map.n) = am * bm;
            if (a_mat && b_mat)
              r.dims = {map.m, map.n};
            else
              r.dims = {(int64_t)r.r.size()};
            return r;
          }
          case BuiltinProductMap::Kind::Outer: {
            r.dims = {map.m, map.n};
            for (int64_t j = 0; j < map.n; ++j)
              for (int64_t i = 0; i < map.m; ++i)
                r.r.push_back(a.r[(size_t)i] * b.r[(size_t)j]);
            return r;
          }
          case BuiltinProductMap::Kind::Inner: {
            T s = T(0.0);
            for (size_t i = 0; i < a.r.size(); ++i) s += a.r[i] * b.r[i];
            r.r = {s};
            return r;
          }
          case BuiltinProductMap::Kind::ScalarScale:
            break;
        }
      }
      // Scalar scale, elementwise on the already-evaluated operands (an
      // argument may hold an RNG call; evaluating twice would draw twice).
      if (a.r.size() != b.r.size() && !is_scalar(a) && !is_scalar(b))
        fail(e.name + ": incompatible lengths", e.raw);
      const size_t n = broadcast_size(a, b);
      r.r.resize(n);
      for (size_t i = 0; i < n; ++i)
        r.r[i] = a.r[a.r.size() == 1 ? 0 : i] * b.r[b.r.size() == 1 ? 0 : i];
      r.dims = broadcast_dims(a, b);
      if ((e.unsized.leaf == mir::UnsizedLeaf::Unknown ||
           mir::is_unsized(e, mir::UnsizedLeaf::Int)) &&
          a.is_int && b.is_int && is_scalar(a) && is_scalar(b) &&
          a.i.size() == 1 && b.i.size() == 1) {
        const int q = int_arith(IntOp::Mul, a.i[0], b.i[0]);
        r.is_int = true;
        r.i = {q};
        r.r = {T((double)q)};
      }
      return r;
    }
    // `A \ v` and `rv / A` are linear solves. stanc spells them with the
    // ordinary division operators, so the divisor's type is what tells a
    // solve from elementwise division by a scalar; `./` is never a solve.
    // The named spellings arrive with the same argument order the operators
    // use, and pick a factorisation family with them: the plain solve, the
    // LLT of a symmetric positive definite matrix, or a triangular solve
    // that reads only the lower triangle.
    const BuiltinSpec* solve_spec =
        shaped_builtin_spec(e.name, e.args.size(), BuiltinShapePolicy::Solve);
    if (solve_spec == nullptr && e.name == "Divide__" && e.args.size() == 2 &&
        mir::is_unsized(e.args.at(1), mir::UnsizedLeaf::Matrix))
      solve_spec =
          shaped_builtin_spec("mdivide_right", 2, BuiltinShapePolicy::Solve);
    if (solve_spec != nullptr) {
      const bool left = solve_spec->solve_left;
      const BuiltinSolveKind kind = solve_spec->solve;
      Value a = eval(e.args[0]), b = eval(e.args[1]);
      const Value& divisor = left ? a : b;
      const Value& dividend = left ? b : a;
      if (divisor.dims.size() != 2)
        fail(e.name + ": divisor is not a matrix", e.raw);
      using Mat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
      // A non-matrix operand is the vector its side implies -- a column
      // under `\`, a row under `/` -- the same rule Times__ follows.
      const auto shaped = [](const Value& v, bool column) {
        const Eigen::Index rows = v.dims.size() == 2
                                      ? (Eigen::Index)v.dims[0]
                                      : (column ? (Eigen::Index)v.r.size() : 1);
        const Eigen::Index cols = v.dims.size() == 2
                                      ? (Eigen::Index)v.dims[1]
                                      : (column ? 1 : (Eigen::Index)v.r.size());
        Mat m(rows, cols);
        for (Eigen::Index j = 0; j < cols; ++j)
          for (Eigen::Index i = 0; i < rows; ++i)
            m(i, j) = v.r.at((size_t)(j * rows + i));
        return m;
      };
      const Mat d = shaped(divisor, true);
      // stan-math solves through whatever Eigen type it is handed, and a
      // vector passed as a one-column matrix takes the matrix code paths,
      // which reassociate -- 1 ULP against CmdStan, measured on `A \ v`. So
      // a vector goes in as a vector, which is also what the graph kernels
      // do (runtime/kernels/matrix_fns.cpp).
      //
      // stan-math checks squareness and the shared extent, and throws the
      // std::invalid_argument CmdStan would.
      const auto left_solve = [&](const auto& x) {
        switch (kind) {
          case BuiltinSolveKind::Spd:
            return Mat(stan::math::mdivide_left_spd(d, x));
          case BuiltinSolveKind::TriLow:
            return Mat(stan::math::mdivide_left_tri_low(d, x));
          default:
            return Mat(stan::math::mdivide_left(d, x));
        }
      };
      const auto right_solve = [&](const auto& x) {
        switch (kind) {
          case BuiltinSolveKind::Spd:
            return Mat(stan::math::mdivide_right_spd(x, d));
          case BuiltinSolveKind::TriLow:
            return Mat(stan::math::mdivide_right_tri_low(x, d));
          default:
            return Mat(stan::math::mdivide_right(x, d));
        }
      };
      Mat out;
      if (dividend.dims.size() == 2) {
        out = left ? left_solve(shaped(dividend, left))
                   : right_solve(shaped(dividend, left));
      } else if (left) {
        Eigen::Matrix<T, Eigen::Dynamic, 1> x(dividend.r.size());
        for (size_t i = 0; i < dividend.r.size(); ++i)
          x((Eigen::Index)i) = dividend.r[i];
        out = left_solve(x);
      } else {
        Eigen::Matrix<T, 1, Eigen::Dynamic> x(dividend.r.size());
        for (size_t i = 0; i < dividend.r.size(); ++i)
          x((Eigen::Index)i) = dividend.r[i];
        out = right_solve(x);
      }
      r.r.resize((size_t)(out.rows() * out.cols()));
      for (Eigen::Index j = 0; j < out.cols(); ++j)
        for (Eigen::Index i = 0; i < out.rows(); ++i)
          r.r[(size_t)(j * out.rows() + i)] = out(i, j);
      if (mir::is_unsized(e, mir::UnsizedLeaf::Matrix))
        r.dims = {(int64_t)out.rows(), (int64_t)out.cols()};
      else
        r.dims = {(int64_t)r.r.size()};
      return r;
    }
    if (e.name == "Modulo__") {
      const long x = as_int(e.args[0]), y = as_int(e.args[1]);
      const long q = int_arith(IntOp::Mod, (int)x, (int)y);
      r.is_int = true;
      r.i = {(int)q};
      r.r = {T((double)q)};
      return r;
    }
    if (e.name == "choose" && e.args.size() == 2) {
      const int q =
          stan::math::choose((int)as_int(e.args[0]), (int)as_int(e.args[1]));
      r.is_int = true;
      r.i = {q};
      r.r = {T((double)q)};
      return r;
    }
    // fma from --O1 partial evaluation (`c + a*b`) or written explicitly:
    // fused like stan-math's, elementwise with scalar broadcast.
    if (e.name == "fma" && e.args.size() == 3) {
      Value a = eval(e.args[0]), b = eval(e.args[1]), c = eval(e.args[2]);
      Value o;
      size_t n = 1;
      bool have_container = false;
      const Value* operands[] = {&a, &b, &c};
      const auto check_pair = [&](size_t i, size_t j) {
        if (is_scalar(*operands[i]) || is_scalar(*operands[j]) ||
            (operands[i]->dims == operands[j]->dims &&
             operands[i]->r.size() == operands[j]->r.size()))
          return;
        fail(matrix_dims_mismatch_message(
                 "fma", std::string(1, "xyz"[i]),
                 function_argument_shape(e.args[i], *operands[i]),
                 std::string(1, "xyz"[j]),
                 function_argument_shape(e.args[j], *operands[j])),
             e.raw);
      };
      check_pair(0, 1);
      if (!is_scalar(a) && !is_scalar(c))
        check_pair(0, 2);
      else
        check_pair(1, 2);
      for (const Value* x : {&a, &b, &c}) {
        if (is_scalar(*x)) continue;
        if (have_container && (x->dims != o.dims || x->r.size() != n))
          fail("fma: incompatible shapes", e.raw);
        n = x->r.size();
        o.dims = x->dims;
        have_container = true;
      }
      o.r.resize(n);
      for (size_t i = 0; i < n; ++i)
        o.r[i] = stan::math::fma(a.r[a.r.size() == 1 ? 0 : i],
                                 b.r[b.r.size() == 1 ? 0 : i],
                                 c.r[c.r.size() == 1 ? 0 : i]);
      return o;
    }
    // Callable transforms share their name/arity dispatch and their typed
    // execution with graph lowering and runtime-control Programs. A
    // `_jacobian` call adds its log Jacobian to the Jacobian sink, when
    // there is one.
    CallableTransformSpec transform;
    if (callable_transform(e.name, &transform) &&
        transform.arity == e.args.size() && transform.structured &&
        transform.direction == TransformDirection::Unconstrain) {
      const Value a = eval(e.args[0]);
      const size_t outer_rank = e.args[0].unsized.depth;
      const bool input_matrix =
          e.args[0].unsized.leaf == mir::UnsizedLeaf::Matrix;
      if (a.dims.size() < outer_rank + (input_matrix ? 2u : 1u))
        fail(e.name + ": incomplete input dimensions", e.raw);
      TransformCall tr;
      tr.kind = transform.kind;
      tr.direction = transform.direction;
      tr.n_in = 1;
      int64_t batch = 1;
      for (size_t i = 0; i < outer_rank; ++i) batch *= a.dims[i];
      tr.in_rows = (int32_t)a.dims[outer_rank];
      tr.in_cols = input_matrix ? (int32_t)a.dims[outer_rank + 1] : 0;
      int64_t rows = 0, cols = 0;
      bool out_matrix = false;
      if (!free_leaf_shape(transform.kind, tr.in_rows, tr.in_cols, &rows, &cols,
                           &out_matrix))
        fail(e.name + ": invalid input container", e.raw);
      tr.batch = (int32_t)batch;
      tr.inner_raw = input_matrix ? tr.in_rows * tr.in_cols : tr.in_rows;
      tr.out_rows = (int32_t)rows;
      tr.out_cols = (int32_t)cols;
      tr.out_len = (int32_t)(batch * (out_matrix ? rows * cols : rows));
      Value o;
      o.dims.assign(a.dims.begin(), a.dims.begin() + outer_rank);
      o.dims.push_back(rows);
      if (out_matrix) o.dims.push_back(cols);
      std::vector<T> reg =
          outer_rank > 0 ? graph_container_order(a.r, a.dims, outer_rank) : a.r;
      tr.in[0] = 0;
      tr.in_len[0] = (int32_t)reg.size();
      tr.out = (int32_t)reg.size();
      reg.resize(reg.size() + (size_t)tr.out_len);
      tr.jac = (int32_t)reg.size();
      reg.emplace_back(T(0));
      run_transform_call(tr, reg.data());
      o.r.assign(reg.begin() + tr.out, reg.begin() + tr.out + tr.out_len);
      if (outer_rank > 0)
        o.r = serialized_container_order(o.r, o.dims, outer_rank);
      return o;
    }
    if (callable_transform(e.name, &transform) &&
        transform.arity == e.args.size()) {
      std::vector<Value> a;
      a.reserve(e.args.size());
      for (const mir::Expr& arg : e.args) a.push_back(eval(arg));
      TransformCall tr;
      tr.kind = transform.kind;
      tr.direction = transform.direction;
      tr.n_in = transform.structured ? 1 : (int8_t)transform.arity;
      Value o;
      o.dims = a[0].dims;
      size_t outer_rank = 0;
      if (!transform.structured) {
        for (int k = 1; k < tr.n_in; ++k) {
          const size_t n = a[(size_t)k].r.size();
          if (n != 1 && n != a[0].r.size())
            fail(e.name + ": bound has incompatible size", e.raw);
        }
        tr.out_len = (int32_t)a[0].r.size();
        tr.inner_raw = tr.out_len;
        if (e.args[0].unsized.depth == 0) {
          const mir::UnsizedLeaf leaf = e.args[0].unsized.leaf;
          tr.eigen = leaf == mir::UnsizedLeaf::Vector      ? 1
                     : leaf == mir::UnsizedLeaf::RowVector ? 2
                     : leaf == mir::UnsizedLeaf::Matrix    ? 3
                                                           : 0;
          if (tr.eigen == 3) tr.rows = static_cast<int32_t>(a[0].dims[0]);
        }
      } else {
        outer_rank = e.args[0].unsized.depth;
        const bool input_matrix =
            e.args[0].unsized.leaf == mir::UnsizedLeaf::Matrix;
        if (o.dims.size() < outer_rank + (input_matrix ? 2u : 1u))
          fail(e.name + ": incomplete input dimensions", e.raw);
        int64_t batch = 1;
        for (size_t i = 0; i < outer_rank; ++i) batch *= o.dims[i];
        const int64_t raw_rows =
            input_matrix ? o.dims[outer_rank] : o.dims.back();
        const int64_t raw_cols = input_matrix ? o.dims[outer_rank + 1] : 0;
        int64_t rows = 0, cols = 0;
        switch (transform.kind) {
          case CallableTransformKind::Ordered:
          case CallableTransformKind::PositiveOrdered:
          case CallableTransformKind::UnitVector:
            rows = raw_rows;
            break;
          case CallableTransformKind::Simplex:
            rows = raw_rows + 1;
            break;
          case CallableTransformKind::SumToZero:
            rows = raw_rows + 1;
            if (input_matrix) cols = raw_cols + 1;
            break;
          case CallableTransformKind::StochasticColumn:
            rows = raw_rows + 1;
            cols = raw_cols;
            break;
          case CallableTransformKind::StochasticRow:
            rows = raw_rows;
            cols = raw_cols + 1;
            break;
          case CallableTransformKind::CholeskyFactorCorr:
          case CallableTransformKind::CorrMatrix:
          case CallableTransformKind::CovMatrix:
            rows = cols = as_int(e.args[1]);
            break;
          case CallableTransformKind::CholeskyFactorCov:
            rows = as_int(e.args[1]);
            cols = as_int(e.args[2]);
            break;
          default:
            fail(e.name + ": invalid structured transform", e.raw);
        }
        tr.batch = (int32_t)batch;
        tr.inner_raw =
            input_matrix ? (int32_t)(raw_rows * raw_cols) : (int32_t)raw_rows;
        tr.out_rows = (int32_t)rows;
        tr.out_cols = (int32_t)cols;
        const bool output_matrix = e.unsized.leaf == mir::UnsizedLeaf::Matrix;
        const int64_t inner_con = output_matrix ? rows * cols : rows;
        tr.out_len = (int32_t)(batch * inner_con);
        o.dims.resize(outer_rank);
        o.dims.push_back(rows);
        if (output_matrix) o.dims.push_back(cols);
      }
      std::vector<T> reg;
      for (int k = 0; k < tr.n_in; ++k) {
        tr.in[k] = (int32_t)reg.size();
        std::vector<T> input =
            transform.structured && k == 0 && outer_rank > 0
                ? graph_container_order(a[0].r, a[0].dims, outer_rank)
                : a[(size_t)k].r;
        tr.in_len[k] = (int32_t)input.size();
        reg.insert(reg.end(), input.begin(), input.end());
      }
      tr.out = (int32_t)reg.size();
      reg.resize(reg.size() + (size_t)tr.out_len);
      tr.jac = (int32_t)reg.size();
      reg.emplace_back(T(0));
      if (std::is_same_v<T, double> && model_types_ &&
          transform.kind == CallableTransformKind::UnitVector &&
          autodiff(e.args[0]))
        unchecked_unit_vector(tr, reg.data());
      else
        run_transform_call(tr, reg.data());
      if (transform.direction == TransformDirection::Jacobian &&
          jacobian_sink_ != nullptr)
        *jacobian_sink_ += reg[(size_t)tr.jac];
      o.r.assign(reg.begin() + tr.out, reg.begin() + tr.out + tr.out_len);
      if (transform.structured && outer_rank > 0)
        o.r = serialized_container_order(o.r, o.dims, outer_rank);
      return o;
    }
    if ((e.name == "PMinus__" || e.name == "minus") && e.args.size() == 1 &&
        mir::is_unsized(e, mir::UnsizedLeaf::Int)) {
      const int x = int_negate((int)as_int(e.args[0]));
      r.is_int = true;
      r.i = {x};
      r.r = {T((double)x)};
      return r;
    }
    if (e.name == "PPlus__" || (e.name == "plus" && e.args.size() == 1))
      return un([](const T& x) { return x; });
    if (e.name == "quad_form_diag" && e.args.size() == 2) {
      // diag(v) * M * diag(v): elementwise row and column scaling.
      Value m = eval(e.args[0]);
      Value v = eval(e.args[1]);
      if (m.dims.size() != 2) fail("quad_form_diag: needs a matrix", e.raw);
      const int64_t R = m.dims[0], C = m.dims[1];
      Value o;
      o.dims = {R, C};
      o.r.resize((size_t)(R * C));
      for (int64_t j = 0; j < C; ++j)
        for (int64_t i = 0; i < R; ++i)
          o.r[(size_t)(j * R + i)] = v.r.at((size_t)i) *
                                     m.r.at((size_t)(j * R + i)) *
                                     v.r.at((size_t)j);
      return o;
    }
    if (const std::optional<GpCov> gp = gp_cov_family(e.name);
        gp && (int)e.args.size() == 2 + gp_cov_hyperparameters(*gp))
      return gp_cross_cov(e, *gp);
    if (const std::optional<GpCov> gp = gp_cov_family(e.name);
        gp && (int)e.args.size() == 1 + gp_cov_hyperparameters(*gp)) {
      Value x = eval(e.args[0]);
      const T sigma = eval(e.args[1]).r.at(0);
      const Value rho = eval(e.args[2]);
      const int64_t N = x.dims.size() == 2 ? x.dims[0] : (int64_t)x.r.size();
      const int64_t D = x.dims.size() == 2 ? x.dims[1] : 1;
      // array[] real is the per-dimension overload, whatever its length.
      const bool per_dimension =
          e.args[2].unsized.depth == 1 || rho.r.size() != 1;
      Value o;
      o.dims = {N, N};
      o.r.resize((size_t)(N * N));
      if (*gp == kGpExpQuad && !per_dimension) {
        // K(i,j) = alpha^2 exp(-|x_i - x_j|^2 / (2 rho^2)); x is array[N]
        // real or array[N] vector[D] in Fortran storage.
        stan::math::check_positive_finite("gp_exp_quad_cov", "magnitude",
                                          sigma);
        stan::math::check_positive_finite("gp_exp_quad_cov", "length scale",
                                          rho.r.at(0));
        for (const T& xi : x.r)
          stan::math::check_not_nan("gp_exp_quad_cov", "x", xi);
        const T a2 = sigma * sigma;
        const T inv2r2 = T(1.0) / (T(2.0) * rho.r.at(0) * rho.r.at(0));
        for (int64_t j = 0; j < N; ++j)
          for (int64_t i = 0; i < N; ++i) {
            T sq = T(0.0);
            for (int64_t d = 0; d < D; ++d) {
              const T diff =
                  x.r.at((size_t)(i + N * d)) - x.r.at((size_t)(j + N * d));
              sq += diff * diff;
            }
            o.r[(size_t)(j * N + i)] = a2 * stan::math::exp(-sq * inv2r2);
          }
        return o;
      }
      using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
      std::vector<Vec> pts((size_t)N, Vec((Eigen::Index)D));
      for (int64_t n = 0; n < N; ++n)
        for (int64_t d = 0; d < D; ++d)
          pts[(size_t)n]((Eigen::Index)d) = x.r.at((size_t)(n + N * d));
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> c;
      if (*gp == kGpPeriodic) {
        if (per_dimension)
          fail(e.name + ": the length scale must be a scalar", e.raw);
        c = stan::math::gp_periodic_cov(pts, sigma, rho.r.at(0),
                                        eval(e.args[3]).r.at(0));
      } else if (per_dimension) {
        c = gp_family_cov(*gp, pts, sigma, rho.r);
      } else {
        c = gp_family_cov(*gp, pts, sigma, rho.r.at(0));
      }
      for (int64_t j = 0; j < N; ++j)
        for (int64_t i = 0; i < N; ++i) o.r[(size_t)(j * N + i)] = c(i, j);
      return o;
    }
    // Integer sums keep their int mirror for downstream size and index use;
    // real sums, like mean/sd/variance and the unary log_sum_exp reduction,
    // ride the registered reduction kernel through the shared CALL bridge.
    if (e.name == "sum" && e.args.size() == 1) {
      Value a = eval(e.args[0]);
      if (a.is_int && a.i.size() == a.r.size()) {
        int total = 0;
        for (int x : a.i) total = int_arith(IntOp::Add, total, x);
        r.is_int = true;
        r.i = {total};
        r.r = {T((double)total)};
        return r;
      }
      if constexpr (std::is_same_v<T, double>) {
        const auto grouping = eigen_sum_grouping(e.args[0]);
        if (grouping && grouping->first != SumGrouping::InOrder) {
          r.r = {sum_grouped(a.r.data(), (int64_t)a.r.size(), grouping->first,
                             grouping->second)};
          return r;
        }
      }
      const BuiltinSpec* reduction = reduction_builtin_spec(e.name, 1);
      if (reduction == nullptr)
        fail("sum: missing reduction descriptor", e.raw);
      std::vector<Value> values;
      values.push_back(std::move(a));
      return builtin_kernel_eval(e, *reduction, std::move(values));
    }
    // mean is the grouped sum over n, as Eigen's mean() computes it for the
    // container Stan Math receives: in order for autodiff values, and for
    // data the grouping of the Eigen view or, for a std::vector, packets.
    if (e.name == "mean" && e.args.size() == 1) {
      Value a = eval(e.args[0]);
      if constexpr (std::is_same_v<T, double>) {
        stan::math::check_nonzero_size("mean", "m", a.r);
        const auto grouping =
            autodiff(e.args[0])
                ? std::pair<SumGrouping, int64_t>{SumGrouping::InOrder, 0}
                : eigen_sum_grouping(e.args[0]).value_or(
                      std::pair<SumGrouping, int64_t>{SumGrouping::Packet, 0});
        r.r = {sum_grouped(a.r.data(), (int64_t)a.r.size(), grouping.first,
                           grouping.second) /
               static_cast<double>(a.r.size())};
        return r;
      }
      const BuiltinSpec* reduction = reduction_builtin_spec(e.name, 1);
      if (reduction == nullptr)
        fail("mean: missing reduction descriptor", e.raw);
      std::vector<Value> values;
      values.push_back(std::move(a));
      return builtin_kernel_eval(e, *reduction, std::move(values));
    }
    // Registered slice/view selections: the shared resolver maps result
    // cells to source cells over this interpreter's first-index-fast
    // storage, with Stan Math's own index checks (out_of_range and
    // domain_error propagate as CmdStan's rejections). Copying a `var` lane
    // shares its node, so adjoints accumulate on the source exactly as the
    // graph's slice kernels scatter-add.
    if (const BuiltinSpec* slice = shaped_builtin_spec(
            e.name, e.args.size(), BuiltinShapePolicy::SliceView)) {
      Value a = eval(e.args[0]);
      Value b;
      BuiltinSliceMap map;
      try {
        if (builtin_slice_is_append(slice->slice)) {
          // Appends map result cells over both operands' concatenated
          // storage; a source cell at or past the left run reads the right.
          b = eval(e.args[1]);
          map =
              builtin_append_map(*slice, function_argument_shape(e.args[0], a),
                                 function_argument_shape(e.args[1], b),
                                 SliceStorageOrder::FirstIndexFast);
        } else {
          std::vector<int64_t> indexes;
          indexes.reserve(e.args.size() - 1);
          for (size_t k = 1; k < e.args.size(); ++k)
            indexes.push_back(as_int(e.args[k]));
          map = builtin_slice_map(*slice, function_argument_shape(e.args[0], a),
                                  indexes, SliceStorageOrder::FirstIndexFast);
        }
      } catch (const std::invalid_argument& error) {
        fail_builtin(e.name, error, e.raw);
      }
      const bool integer = a.is_int &&
                           map.result.value == FunctionArgumentKind::Integer &&
                           (!builtin_slice_is_append(slice->slice) || b.is_int);
      const int64_t split = (int64_t)a.r.size();
      r.dims = map.result.dimensions;
      r.is_int = integer;
      r.r.reserve((size_t)map.count);
      if (integer) r.i.reserve((size_t)map.count);
      const auto emit_cell = [&](int64_t cell) {
        const Value& source = cell < split ? a : b;
        const size_t index = (size_t)(cell < split ? cell : cell - split);
        r.r.push_back(source.r.at(index));
        if (integer) r.i.push_back(source.i.at(index));
      };
      switch (map.kind) {
        case BuiltinSliceMap::Kind::Contiguous:
          for (int64_t k = 0; k < map.count; ++k) emit_cell(map.offset + k);
          break;
        case BuiltinSliceMap::Kind::Strided:
          for (int64_t k = 0; k < map.count; ++k)
            emit_cell(map.offset + k * map.stride);
          break;
        case BuiltinSliceMap::Kind::Transpose: {
          const int64_t rows = map.result.dimensions[0];
          const int64_t columns = map.result.dimensions[1];
          for (int64_t k = 0; k < map.count; ++k)
            emit_cell(k / rows + columns * (k % rows));
          break;
        }
        case BuiltinSliceMap::Kind::Gather:
          for (const int64_t source : map.gather) emit_cell(source);
          break;
      }
      return r;
    }
    if (e.name == "tcrossprod" && e.args.size() == 1) {
      Value a = eval(e.args[0]);
      if (a.dims.size() != 2) fail("tcrossprod: needs a matrix", e.raw);
      const int64_t rows = a.dims[0], cols = a.dims[1];
      r.dims = {rows, rows};
      r.r.assign((size_t)(rows * rows), T(0.0));
      for (int64_t j = 0; j < rows; ++j)
        for (int64_t k = 0; k < cols; ++k) {
          const T& rhs = a.r.at((size_t)(k * rows + j));
          for (int64_t i = 0; i < rows; ++i)
            r.r[(size_t)(j * rows + i)] += a.r.at((size_t)(k * rows + i)) * rhs;
        }
      return r;
    }
    if (e.name == "prod") {
      Value a = eval(e.args[0]);
      if (a.r.empty()) {
        r.r = {T(1.0)};
        return r;
      }
      const bool eigen_container =
          e.args[0].unsized.depth == 0 &&
          (e.args[0].unsized.leaf == mir::UnsizedLeaf::Vector ||
           e.args[0].unsized.leaf == mir::UnsizedLeaf::RowVector);
      const ExpressionLayout layout =
          udf_depth_ == 0 ? mir::source_expression_layout(e.args[0])
                          : ExpressionLayout::unknown();
      if (!eigen_container || !layout.known()) {
        T product = T(1.0);
        for (const T& value : a.r) product *= value;
        r.r = {product};
        return r;
      }
      if (layout.kind == ExpressionLayout::Kind::Scalar) {
        T product = a.r[0];
        for (size_t i = 1; i < a.r.size(); ++i) product *= a.r[i];
        r.r = {product};
        return r;
      }
      if (layout.kind == ExpressionLayout::Kind::Direct &&
          layout.element_offset != 0) {
        if constexpr (std::is_same_v<T, double>) {
          r.r = {prod_phased(a.r.data(), static_cast<int64_t>(a.r.size()),
                             layout.element_offset)};
          return r;
        }
        T product = T(1.0);
        for (const T& value : a.r) product *= value;
        r.r = {product};
        return r;
      }
      // Match the address-independent packet grouping used by the compiled
      // generated-quantities kernel.  A direct Map (including the Map used
      // by stan::math::prod(std::vector)) can pick a different alignedStart
      // when this vector's allocation is shifted under AVX.
      using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
      const Eigen::Map<const Vec> input(a.r.data(), a.r.size());
      r.r = {stan::math::prod(
          input.unaryExpr(Eigen::internal::core_cast_op<T, T>()))};
      return r;
    }
    if ((e.name == "diag_pre_multiply" || e.name == "diag_post_multiply") &&
        e.args.size() == 2) {
      const bool pre = e.name.find("_pre_") != std::string::npos;
      Value v = eval(e.args[pre ? 0 : 1]);
      Value m = eval(e.args[pre ? 1 : 0]);
      if (m.dims.size() != 2) fail(e.name + ": needs a matrix argument", e.raw);
      const int64_t R = m.dims[0], C = m.dims[1];
      Value o;
      o.dims = {R, C};
      o.r.resize((size_t)(R * C));
      for (int64_t j = 0; j < C; ++j)
        for (int64_t i = 0; i < R; ++i)
          o.r[(size_t)(j * R + i)] =
              m.r.at((size_t)(j * R + i)) * v.r.at((size_t)(pre ? i : j));
      return o;
    }
    // Registered predicates: the shared evaluator answers the operator
    // spellings and their logical_* library names identically. Comparisons
    // keep cmp's broadcasting and int-scalar rules; negation maps
    // elementwise as before; the IEEE classifications stay scalar.
    if (const BuiltinSpec* pred = shaped_builtin_spec(
            e.name, e.args.size(), BuiltinShapePolicy::Predicate)) {
      if (pred->arity == 2)
        return cmp([pred](double x, double y) {
          return evaluate_predicate_builtin(*pred, x, y) != 0;
        });
      if (pred->predicate == BuiltinPredicate::Negation)
        return un([pred](const T& x) {
          return T((double)evaluate_predicate_builtin(*pred, val(x)));
        });
      Value a = eval(e.args[0]);
      if (a.r.size() != 1) fail(e.name + ": needs a scalar", e.raw);
      const int answer = evaluate_predicate_builtin(*pred, val(a.r[0]));
      r.is_int = true;
      r.i = {answer};
      r.r = {T((double)answer)};
      return r;
    }
    if (e.name == "max" || e.name == "min") {
      const mir::ExtremaCall native = native_extrema_ && udf_depth_ == 0
                                          ? mir::extrema_call(e)
                                          : mir::ExtremaCall{};
      const bool real_container =
          native.surface == mir::ExtremaSurface::RealVector ||
          native.surface == mir::ExtremaSurface::RealMatrix ||
          native.surface == mir::ExtremaSurface::RealArray;
      if (native.kind != mir::ExtremaKind::Legacy && real_container) {
        // A bare matrix transpose is deliberately refused by graph lowering:
        // Eigen's transpose evaluator has a packet order that cannot be
        // reconstructed from a materialized col-major transpose. Preserve
        // that evaluator here as the fallback contract, including its
        // platform-dependent NaN and signed-zero selection.
        const mir::Expr& operand = e.args[0];
        const bool bare_matrix_transpose =
            (operand.name == "Transpose__" || operand.name == "transpose") &&
            operand.args.size() == 1 &&
            operand.args[0].kind == mir::Expr::Var &&
            operand.args[0].unsized.depth == 0 &&
            operand.args[0].unsized.leaf == mir::UnsizedLeaf::Matrix;
        if (bare_matrix_transpose) {
          Value source = eval(operand.args[0]);
          if (source.dims.size() != 2 || source.dims[0] < 0 ||
              source.dims[1] < 0 ||
              (source.dims[0] != 0 &&
               source.dims[1] >
                   std::numeric_limits<int64_t>::max() / source.dims[0]) ||
              source.dims[0] * source.dims[1] !=
                  static_cast<int64_t>(source.r.size()))
            fail("min/max matrix transpose has invalid dimensions", e.raw);
          if (source.r.empty()) {
            r.r = {native.kind == mir::ExtremaKind::Min
                       ? T(std::numeric_limits<double>::infinity())
                       : T(-std::numeric_limits<double>::infinity())};
            return r;
          }
          using Mat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
          const Eigen::Map<const Mat> matrix(source.r.data(), source.dims[0],
                                             source.dims[1]);
          r.r = {native.kind == mir::ExtremaKind::Min
                     ? stan::math::min(matrix.transpose())
                     : stan::math::max(matrix.transpose())};
          return r;
        }
        Value a = eval(e.args[0]);
        if (a.r.empty()) {
          r.r = {native.kind == mir::ExtremaKind::Min
                     ? T(std::numeric_limits<double>::infinity())
                     : T(-std::numeric_limits<double>::infinity())};
          return r;
        }
        const ExpressionLayout layout =
            mir::source_expression_layout(e.args[0]);
        if (layout.kind == ExpressionLayout::Kind::Direct &&
            layout.element_offset != 0) {
          if constexpr (std::is_same_v<T, double>) {
            r.r = {T(extrema_phased(
                a.r.data(), static_cast<int64_t>(a.r.size()),
                layout.element_offset, native.kind == mir::ExtremaKind::Max))};
            return r;
          }
        }
        if (!layout.packet_access()) {
          // Indexed views have no packet traversal.  Keep the same strict
          // comparison and ascending coefficient order as Eigen's default
          // redux path; this also covers matrix rows and gathers.
          const auto vmax = [](const T& x, const T& y) {
            return val(x) < val(y) ? y : x;
          };
          const auto vmin = [](const T& x, const T& y) {
            return val(y) < val(x) ? y : x;
          };
          T m = a.r.at(0);
          for (const T& x : a.r)
            m = native.kind == mir::ExtremaKind::Max ? vmax(m, x) : vmin(m, x);
          r.r = {m};
          return r;
        }
        // The std::vector backing an interpreted value has no aligned-owning
        // address contract.  Clear DirectAccessBit but retain packet access,
        // making lane zero Eigen's packet start just as for CmdStan's owning
        // vector and the graph kernel.
        using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
        const Eigen::Map<const Vec> input(a.r.data(), a.r.size());
        const auto owning_grouping =
            input.unaryExpr(Eigen::internal::core_cast_op<T, T>());
        r.r = {native.kind == mir::ExtremaKind::Min
                   ? stan::math::min(owning_grouping)
                   : stan::math::max(owning_grouping)};
        return r;
      }
      // std::max/min semantics on values, not fmax/fmin: NaN handling and
      // tie selection must not change under the template.
      const auto vmax = [](const T& x, const T& y) {
        return val(x) < val(y) ? y : x;
      };
      const auto vmin = [](const T& x, const T& y) {
        return val(y) < val(x) ? y : x;
      };
      Value a = eval(e.args[0]);
      if (e.args.size() == 2) {
        Value b = eval(e.args[1]);
        const T m = e.name == "max" ? vmax(a.r.at(0), b.r.at(0))
                                    : vmin(a.r.at(0), b.r.at(0));
        r.is_int = a.is_int && b.is_int;
        if (r.is_int) r.i = {(int)val(m)};
        r.r = {m};
        return r;
      }
      if (a.r.empty()) {
        if (a.is_int) {
          // Preserve Stan Math's exception class and diagnostic for the
          // excluded integer-container overload.
          if (e.name == "min")
            (void)stan::math::min(a.i);
          else
            (void)stan::math::max(a.i);
        }
        r.r = {e.name == "min" ? T(std::numeric_limits<double>::infinity())
                               : T(-std::numeric_limits<double>::infinity())};
        return r;
      }
      T m = a.r.at(0);
      for (const T& x : a.r) m = e.name == "max" ? vmax(m, x) : vmin(m, x);
      r.is_int = a.is_int;
      if (r.is_int) r.i = {(int)val(m)};
      r.r = {m};
      return r;
    }
    if (e.name == "FnMakeArray" || e.name == "FnMakeRowVec") {
      Value o;
      // Row-vector/matrix literals in Stan are always real-valued, and an empty
      // literal carries no integer elements.
      o.is_int = (e.name == "FnMakeArray") && !e.args.empty();
      bool have_elem = false;
      bool rows_mode = false;
      int64_t row_len = 0;
      std::vector<int64_t> elem_dims;  // shape of one element, once known
      for (const auto& a : e.args) {
        Value v2 = eval(a);
        // Container identity is independent of storage width. In particular,
        // nested singleton arrays and length-one Eigen leaves still add a
        // logical axis; treating them as scalars collapses the dimensions
        // later consumed by graph and register-program lowering.
        const bool is_container = !is_scalar(v2);
        if (!have_elem) {
          have_elem = true;
          rows_mode = is_container;
          if (rows_mode) {
            row_len = (int64_t)v2.r.size();
            elem_dims = v2.dims;
          }
        } else if (is_container != rows_mode) {
          throw std::invalid_argument(
              e.name + ": cannot mix scalar and non-scalar elements");
        } else if (rows_mode &&
                   ((int64_t)v2.r.size() != row_len || v2.dims != elem_dims)) {
          throw std::invalid_argument(
              e.name + ": all elements must have identical shape");
        }
        if (rows_mode) {
          // Row-vector / container elements: collect row-major, then transpose.
          o.r.insert(o.r.end(), v2.r.begin(), v2.r.end());
          if (o.is_int && v2.is_int && v2.i.size() == v2.r.size())
            o.i.insert(o.i.end(), v2.i.begin(), v2.i.end());
          else
            o.is_int = false;
          continue;
        }
        o.r.push_back(v2.r.at(0));
        if (o.is_int && v2.is_int && !v2.i.empty())
          o.i.push_back(v2.i[0]);
        else
          o.is_int = false;
      }
      if (!o.is_int) o.i.clear();
      if (rows_mode) {
        // Rows arrived row-by-row; store column-major. Each element is
        // already first-index-fastest in itself, so sending its cell j to
        // j*R+i makes the whole result first-index-fastest over {R} ++ the
        // element's extents, at any rank.
        const int64_t R = (int64_t)e.args.size(), C = row_len;
        if (o.r.size() != (size_t)R * (size_t)C ||
            (o.is_int && o.i.size() != (size_t)R * (size_t)C))
          throw std::invalid_argument(e.name +
                                      ": inconsistent element storage size");
        std::vector<T> cm((size_t)R * (size_t)C);
        for (int64_t i = 0; i < R; ++i)
          for (int64_t j = 0; j < C; ++j)
            cm[(size_t)(j * R + i)] = o.r[(size_t)(i * C + j)];
        o.r = std::move(cm);
        if (o.is_int) {
          std::vector<int> cm_i((size_t)R * (size_t)C);
          for (int64_t i = 0; i < R; ++i)
            for (int64_t j = 0; j < C; ++j)
              cm_i[(size_t)(j * R + i)] = o.i[(size_t)(i * C + j)];
          o.i = std::move(cm_i);
        }
      }
      if (rows_mode) {
        // Keep the element's own extents instead of collapsing them into
        // one. The placement above does not pin them down -- Fortran order
        // over {2,4} is byte-for-byte Fortran order over {2,2,2} -- but
        // graph_order permutes by exactly these extents on the way to a
        // slot, and eval_indexed strides by them, so a collapsed shape
        // silently transposes the trailing two axes of every array literal
        // of rank 3 or deeper.
        // The extents still have to multiply out to the storage, because
        // graph_order walks them to place every cell; one axis is the
        // honest answer for anything that cannot say more.
        o.dims = {(int64_t)e.args.size()};
        int64_t elem_n = 1;
        for (int64_t d : elem_dims) elem_n *= d;
        if (elem_dims.empty() || elem_n != row_len)
          o.dims.push_back(row_len);
        else
          o.dims.insert(o.dims.end(), elem_dims.begin(), elem_dims.end());
      } else {
        o.dims = {(int64_t)o.r.size()};
      }
      return o;
    }
    // Registered shape queries answer through the shared resolver, with
    // vector orientation from the MIR type -- the same source the graph
    // reads, so the two paths cannot drift. FnLength is the compiler's
    // spelling of stan::math::size: the outer length of an array, and the
    // element count of a vector or matrix.
    if (const BuiltinSpec* query =
            e.args.size() == 1
                ? shaped_builtin_spec(e.name == "FnLength" ? "size" : e.name, 1,
                                      BuiltinShapePolicy::ShapeQuery)
                : nullptr) {
      // A shape query reads only the extents of its argument. Read a named
      // value in place: a copy costs O(size) per query, and a loop whose
      // bound is size(x) re-evaluates that bound on every iteration.
      const Value* named =
          e.args[0].kind == mir::Expr::Var ? lookup(e.args[0].name) : nullptr;
      Value owned;
      if (named == nullptr) owned = eval(e.args[0]);
      const Value& a = named != nullptr ? *named : owned;
      // Integer values may carry only the int mirror.
      const int64_t storage = static_cast<int64_t>(
          a.is_int && a.r.size() != a.i.size() ? a.i.size() : a.r.size());
      std::vector<int64_t> dims = a.dims;
      if (dims.empty() && e.args[0].unsized.depth != 0) dims = {storage};
      std::vector<int64_t> answer;
      try {
        answer = builtin_shape_query(
            *query,
            function_argument_shape(e.args[0], a.is_int, dims, storage));
      } catch (const std::invalid_argument& error) {
        fail_builtin(e.name, error, e.raw);
      }
      r.is_int = true;
      if (query->shape_query == BuiltinShapeQueryKind::Dims)
        r.dims = {(int64_t)answer.size()};
      for (int64_t v : answer) {
        r.i.push_back((int)v);
        r.r.push_back(T((double)v));
      }
      return r;
    }
    // Scalar unaries from the shared list, so transformed data and
    // generated quantities accept exactly what the log-density path does.
    // Evaluate the table's value formula on doubles on every route. An ODE
    // fallback instantiates this on var; one arena callback node applies the
    // same ordered pullback without selecting a second implementation. Keep
    // `x`, `y`, and the callback's `seed` visible to that shared expression.
#define STANLI_INTERP_UNARY(code, ufn, VAL, DELTA, TOPOLOGY)              \
  if (builtin != nullptr && builtin->opcode == code) {                    \
    return un([](const T& arg) {                                          \
      const double x = val(arg);                                          \
      const double y = VAL;                                               \
      if constexpr (std::is_same_v<T, double>) {                          \
        return y;                                                         \
      } else {                                                            \
        if (!unary_has_pullback(TOPOLOGY, x)) return T(y);                \
        return stan::math::make_callback_var(y, [arg](auto& vi) mutable { \
          const double x = stan::math::value_of(arg);                     \
          const double y = vi.val();                                      \
          const double seed = vi.adj();                                   \
          arg.adj() += (DELTA);                                           \
        });                                                               \
      }                                                                   \
    });                                                                   \
  }
    STANLI_SCALAR_UNARY_LIST(STANLI_INTERP_UNARY)
#undef STANLI_INTERP_UNARY

    // Every remaining registered real-result builtin executes through its
    // graph kernel: a registry entry plus a kernel is complete interpreter
    // support for a new function, with no branch here. The named branches
    // above handle comparisons, scalar unaries and a few special forms;
    // integer results were answered by the shared integer evaluators
    // earlier. Policy-shaped builtins resolve by name and arity
    // so that hand-built MIR without numeric metadata still dispatches.
    if (const BuiltinSpec* ctor = shaped_builtin_spec(
            e.name, e.args.size(), BuiltinShapePolicy::Constructor))
      return constructor_eval(e, *ctor);
    if (const BuiltinSpec* paired = shaped_builtin_spec(
            e.name, e.args.size(), BuiltinShapePolicy::PairedReduction))
      return paired_reduction_eval(e, *paired);
    if (const BuiltinSpec* grouped = shaped_builtin_spec(
            e.name, e.args.size(), BuiltinShapePolicy::GroupedReduction))
      return grouped_dot_eval(e, *grouped);
    if (const BuiltinSpec* matrix = shaped_builtin_spec(
            e.name, e.args.size(), BuiltinShapePolicy::MatrixOp))
      return matrix_op_eval(e, *matrix);
    // An RNG descriptor never reaches the pure-kernel bridge: draws carry
    // stream state the host hook owns, and outside a hook-equipped context
    // the call stays unsupported rather than invoking OP_RNG bare.
    const auto pure_kernel_shape = [](const BuiltinSpec& spec) {
      return spec.shape != BuiltinShapePolicy::Rng &&
             spec.shape != BuiltinShapePolicy::Product &&
             spec.shape != BuiltinShapePolicy::Solve;
    };
    const BuiltinSpec* kernel_builtin =
        builtin != nullptr && builtin->result == FunctionArgumentKind::Real &&
                pure_kernel_shape(*builtin)
            ? builtin
            : reduction_builtin_spec(e.name, e.args.size());
    const bool named_builtin =
        kernel_builtin == nullptr &&
        function_spec(e.name, e.args.size(), FunctionFamily::Builtin) !=
            nullptr;
    if (kernel_builtin != nullptr || named_builtin) {
      std::vector<Value> values;
      values.reserve(e.args.size());
      for (const mir::Expr& arg : e.args) values.push_back(eval(arg));
      if (kernel_builtin == nullptr) {
        // Hand-built MIR may carry no numeric metadata, so the typed
        // resolution above found nothing. Kind each argument from its
        // evaluated value and select the overload the metadata-carrying
        // path would have picked.
        uint64_t integer_arguments = 0;
        for (size_t k = 0; k < values.size(); ++k)
          if (values[k].is_int ||
              e.args[k].unsized.leaf == mir::UnsizedLeaf::Int)
            integer_arguments |= uint64_t{1} << k;
        const FunctionSpec* named =
            function_spec(e.name, e.args.size(), integer_arguments,
                          FunctionArgumentKind::Real);
        if (named != nullptr && named->builtin() != nullptr &&
            named->builtin()->result == FunctionArgumentKind::Real &&
            pure_kernel_shape(*named->builtin()))
          kernel_builtin = named->builtin();
      }
      if (kernel_builtin != nullptr)
        return builtin_kernel_eval(e, *kernel_builtin, std::move(values));
    }

    if (const auto wiener = wiener_form(e.name, e.args.size()))
      return wiener_packed_eval(e, *wiener);
    if (registered != nullptr && registered->density() != nullptr)
      return density_eval(e, *registered->density());
    // Hand-built MIR without numeric metadata resolves densities by name
    // and arity, the way the builtin tail above does; density_eval kinds
    // each argument from its evaluated value.
    if (registered == nullptr)
      if (const FunctionSpec* named_density =
              function_spec(e.name, e.args.size(), FunctionFamily::Density);
          named_density != nullptr && named_density->density() != nullptr)
        return density_eval(e, *named_density->density());

    if (e.name == "eval" && e.args.size() == 1) return eval(e.args[0]);
    if (e.name == "log_mix" && e.args.size() == 3) {
      const T theta = eval(e.args[0]).r.at(0);
      const T lambda1 = eval(e.args[1]).r.at(0);
      const T lambda2 = eval(e.args[2]).r.at(0);
      r.r = {stan::math::log_mix(theta, lambda1, lambda2)};
      return r;
    }
    if (e.name == "gaussian_dlm_obs_lpdf" && e.args.size() == 7) {
      std::vector<Value> a;
      for (const mir::Expr& arg : e.args) a.push_back(eval(arg));
      if (a[0].dims.size() != 2 || a[2].dims.size() != 2)
        fail(e.name + ": y and G must be matrices", e.raw);
      std::vector<T> packed;
      uint8_t packed_active = 0;
      const bool typed = !std::is_same_v<T, double> || model_types_;
      for (size_t k = 1; k < 7; ++k) {
        packed.insert(packed.end(), a[k].r.begin(), a[k].r.end());
        if (typed && !e.args[k].data_only) packed_active = 1;
      }
      const bool propto = this->propto(e);
      const bool y_active = typed && !e.args[0].data_only;
      const uint8_t activity =
          (uint8_t)((y_active ? 1u : 0u) | (packed_active << 1));
      const uint8_t variant =
          (uint8_t)((propto ? 1u : 0u) |
                    (propto && activity != 0 ? kMatrixActiveForward : 0u));
      std::vector<std::vector<T>> inputs;
      inputs.push_back(std::move(a[0].r));
      inputs.push_back(std::move(packed));
      r.r = {run_kernel_call(
          e, OP_GAUSSIAN_DLM_OBS_LPDF, variant, activity,
          {(int)a[0].dims[0], (int)a[0].dims[1], (int)a[2].dims[0],
           e.args[3].unsized.leaf == mir::UnsizedLeaf::Matrix ? 1 : 0},
          std::move(inputs), 1)[0]};
      return r;
    }
    if ((e.name == "csr_matrix_times_vector" && e.args.size() == 6) ||
        (e.name == "csr_to_dense_matrix" && e.args.size() == 5)) {
      const bool product = e.name == "csr_matrix_times_vector";
      std::vector<int> idata = {(int)as_int(e.args[0]), (int)as_int(e.args[1])};
      for (size_t k = 3; k < 5; ++k) {
        const Value value = eval(e.args[k]);
        idata.push_back((int)value.r.size());
        for (size_t j = 0; j < value.r.size(); ++j)
          idata.push_back(value.i.size() == value.r.size()
                              ? value.i[j]
                              : (int)val(value.r[j]));
      }
      const int m = idata[0], n = idata[1];
      std::vector<std::vector<T>> inputs;
      uint8_t activity = 0;
      inputs.push_back(eval(e.args[2]).r);
      if constexpr (!std::is_same_v<T, double>)
        if (!e.args[2].data_only) activity |= 1;
      if (product) {
        inputs.push_back(eval(e.args[5]).r);
        if constexpr (!std::is_same_v<T, double>)
          if (!e.args[5].data_only) activity |= 2;
      }
      r.r = run_kernel_call(
          e, product ? OP_CSR_MATRIX_TIMES_VECTOR : OP_CSR_TO_DENSE_MATRIX, 0,
          activity, std::move(idata), std::move(inputs),
          product ? m : (int64_t)m * n);
      if (product)
        r.dims = {(int64_t)m};
      else
        r.dims = {(int64_t)m, (int64_t)n};
      return r;
    }
    if (e.name == "csr_extract_w" && e.args.size() == 1) {
      Value a = eval(e.args[0]);
      if (a.dims.size() != 2)
        fail("csr_extract_w: argument must be a matrix", e.raw);
      const int64_t rows = a.dims[0], cols = a.dims[1];
      using Mat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
      Eigen::Map<const Mat> matrix(a.r.data(), rows, cols);
      const auto weights = stan::math::csr_extract_w(matrix);
      r.r.assign(weights.data(), weights.data() + weights.size());
      r.dims = {(int64_t)r.r.size()};
      return r;
    }
    // csr_extract_v (column indices) and csr_extract_u (row-start offsets)
    // are the integer companions to csr_extract_w. stan-math needs a
    // concrete (double) sparse view, so evaluate the value_of matrix.
    if ((e.name == "csr_extract_v" || e.name == "csr_extract_u") &&
        e.args.size() == 1) {
      Value a = eval(e.args[0]);
      if (a.dims.size() != 2)
        fail(e.name + ": argument must be a matrix", e.raw);
      Eigen::MatrixXd matrix(a.dims[0], a.dims[1]);
      for (int64_t k = 0; k < (int64_t)a.r.size(); ++k)
        matrix.data()[k] = val(a.r[(size_t)k]);
      const std::vector<int> idx = e.name == "csr_extract_v"
                                       ? stan::math::csr_extract_v(matrix)
                                       : stan::math::csr_extract_u(matrix);
      r.is_int = true;
      r.dims = {(int64_t)idx.size()};
      r.i.assign(idx.begin(), idx.end());
      r.r.reserve(idx.size());
      for (const int x : idx) r.r.push_back(T((double)x));
      return r;
    }
    if constexpr (std::is_same_v<T, double>) {
      if (hooks_.fun && hooks_.fun(*this, e, &r)) return r;
    }
    fail("unsupported function " + e.name, e.raw);
  }
};

extern template class MirInterp<double>;
extern template class MirInterp<stan::math::var>;

}  // namespace stanli

#endif
