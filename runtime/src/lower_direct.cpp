// compile_model's direct path: MIR -> one StanLIR program for log_prob and
// one for write_array (stanlir_lower_mir.hpp, lower_mir_model).
//
// The Lowering here is a host only (lower_host.hpp). It prepares the data
// (transformed data runs once in the MIR interpreter), evaluates sizes and
// data-only expressions, lays out the parameters and names the columns, and
// supplies the solver hooks (region_higher_order). The programs come from
// lower_mir_model alone.
#include "lower_host.hpp"
#include "lower_work.hpp"
#include "lower_worker.hpp"

#include <stanli/compile.hpp>
#include <stanli/debug_switch.hpp>
#include <stanli/execution_report.hpp>
#include <stanli/large_stack.hpp>
#include <stanli/optable.hpp>
#include <stanli/parfor_loop.hpp>
#include <stanli/row_kernel.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/threading.hpp>

#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace stanli {
namespace lower_detail {

namespace {

ir::OuterValue outer_of_slot(const Lowering& lo, const SlotInfo& si,
                             int64_t len, bool is_int, bool static_var) {
  ir::OuterValue ov;
  ov.len = len;
  ov.kind = si.kind;
  ov.rows = si.rows;
  ov.cols = si.cols;
  if (is_array(si)) {
    const ArrayShape& arr = lo.array_shape(si);
    ov.dims = arr.dims;
    ov.leaf = arr.leaf;
  }
  ov.is_int = is_int;
  ov.static_var = static_var;
  ov.active = static_var;
  return ov;
}

// The constrain kernel of a parameter read.
void constrain_kernel(Lowering& lo, const mir::Stmt& s,
                      const Lowering::ParamShape& shape, bool write_array,
                      ir::ParamRead* pr) {
  const mir::Transform& tr = *s.read_transform;
  const auto constant = [&](double x) {
    pr->args.push_back(nullptr);
    pr->constants.push_back(x);
  };
  const auto arg = [&](const mir::Expr& e) {
    pr->args.push_back(&e);
    pr->constants.push_back(0.0);
  };
  uint16_t& opcode = pr->opcode;
  switch (tr.kind) {
    case mir::Transform::Identity:
      opcode = 0;
      return;
    case mir::Transform::Lower:
      opcode = OP_CONSTRAIN_LOWER;
      arg(tr.args[0]);
      break;
    case mir::Transform::Upper:
      opcode = OP_CONSTRAIN_UPPER;
      arg(tr.args[0]);
      break;
    case mir::Transform::LowerUpper:
      opcode = OP_CONSTRAIN_LU;
      arg(tr.args[0]);
      arg(tr.args[1]);
      break;
    case mir::Transform::CholeskyCorr:
      opcode = OP_CONSTRAIN_CHOL_CORR;
      break;
    case mir::Transform::Simplex:
      opcode = OP_CONSTRAIN_SIMPLEX;
      break;
    case mir::Transform::Ordered:
      opcode = OP_CONSTRAIN_ORDERED;
      break;
    case mir::Transform::PositiveOrdered:
      opcode = OP_CONSTRAIN_POS_ORDERED;
      break;
    case mir::Transform::Offset:
      opcode = OP_CONSTRAIN_OFFSET_MULT;
      arg(tr.args[0]);
      constant(1.0);
      break;
    case mir::Transform::Multiplier:
      opcode = OP_CONSTRAIN_OFFSET_MULT;
      constant(0.0);
      arg(tr.args[0]);
      break;
    case mir::Transform::OffsetMultiplier:
      opcode = OP_CONSTRAIN_OFFSET_MULT;
      arg(tr.args[0]);
      arg(tr.args[1]);
      break;
    case mir::Transform::UnitVector:
      opcode = OP_CONSTRAIN_UNIT_VECTOR;
      break;
    case mir::Transform::SumToZero:
      opcode = shape.leaf == ViewKind::Matrix ? OP_CONSTRAIN_SUM_TO_ZERO_MAT
                                              : OP_CONSTRAIN_SUM_TO_ZERO;
      break;
    case mir::Transform::Correlation:
      opcode = OP_CONSTRAIN_CORR_MATRIX;
      break;
    case mir::Transform::Covariance:
      opcode = OP_CONSTRAIN_COV_MATRIX;
      break;
    case mir::Transform::CholeskyCov:
      opcode = OP_CONSTRAIN_CHOL_COV;
      break;
    case mir::Transform::StochasticColumn:
      opcode = OP_CONSTRAIN_STOCHASTIC_COLUMN;
      break;
    case mir::Transform::StochasticRow:
      opcode = OP_CONSTRAIN_STOCHASTIC_ROW;
      break;
    default:
      lo.fail("this parameter constraint is not supported yet", tr.raw);
  }
  const auto imm = [&](int64_t v, const char* what) {
    return (int32_t)lo.checked_immediate(v, what);
  };
  if (opcode == OP_CONSTRAIN_SIMPLEX || opcode == OP_CONSTRAIN_ORDERED ||
      opcode == OP_CONSTRAIN_POS_ORDERED ||
      opcode == OP_CONSTRAIN_UNIT_VECTOR || opcode == OP_CONSTRAIN_SUM_TO_ZERO)
    pr->idata = {imm(shape.n_batch, "structured parameter batch"),
                 imm(shape.inner_raw, "structured raw leaf"),
                 imm(shape.inner_con, "structured constrained leaf")};
  if (opcode == OP_CONSTRAIN_CHOL_CORR || opcode == OP_CONSTRAIN_CORR_MATRIX ||
      opcode == OP_CONSTRAIN_COV_MATRIX || opcode == OP_CONSTRAIN_CHOL_COV ||
      opcode == OP_CONSTRAIN_STOCHASTIC_COLUMN ||
      opcode == OP_CONSTRAIN_STOCHASTIC_ROW ||
      opcode == OP_CONSTRAIN_SUM_TO_ZERO_MAT)
    pr->idata = {imm(shape.n_batch, "structured parameter batch"),
                 imm(shape.inner_raw, "structured raw leaf"),
                 imm(shape.matrix_rows, "structured matrix rows"),
                 imm(shape.matrix_cols, "structured matrix columns")};
  // CmdStan's write_array runs the double overload, which checks the norm.
  if (opcode == OP_CONSTRAIN_UNIT_VECTOR && write_array)
    pr->variant = kUnitVectorChecksNorm;
}

class DirectHost {
 public:
  DirectHost(Lowering& lo, const mir::Program& p, const CompileOptions& o)
      : lo_(lo), p_(p), options_(o) {}

  CompiledModel run() {
    lay_out_parameters();
    CompiledModel cm;
    cm.param_names = param_names_;
    cm.unc_params = unc_params_;
    cm.n_unconstrained = n_unconstrained_;
    if (p_.generate_quantities.empty() || !options_.include_jacobian) {
      lower_log_prob(cm);
      return cm;
    }
    if (!write_array_alongside()) {
      lower_log_prob(cm);
      lower_write_array(cm);
      return cm;
    }
    // write_array lowers on a second thread, in a copy of the host that
    // this thread does not touch while it runs. The worker is declared
    // last, so an error here joins it before the copy goes away; a
    // log_prob error wins over the worker's, as in sequence.
    Lowering wa_lo = lo_.fork_region_trial();
    wa_lo.tuples = lo_.tuples;
    DirectHost wa_host(wa_lo, p_, options_);
    wa_host.copy_layout(*this);
    CompiledModel wa_cm;
    LowerWorker worker;
    const bool started =
        worker.start([&] { wa_host.lower_write_array(wa_cm); });
    lower_log_prob(cm);
    if (!started) {
      lower_write_array(cm);
      return cm;
    }
    worker.rethrow_if_failed();
    cm.write_array = std::move(wa_cm.write_array);
    cm.write_array->lowered_in_parallel = true;
    return cm;
  }

 private:
  // The parameter layout of `other`, which has laid out the same program.
  void copy_layout(const DirectHost& other) {
    params_ = other.params_;
    tuple_layouts_ = other.tuple_layouts_;
    order_ = other.order_;
    param_names_ = other.param_names_;
    unc_params_ = other.unc_params_;
    n_unconstrained_ = other.n_unconstrained_;
  }

  // Whether write_array lowers on a second thread while log_prob lowers
  // (CompileOptions::parallel_write_array, STANLI_PARALLEL_WA). Auto takes
  // the second thread when both sections have enough to lower and the
  // data that the copy of the host duplicates is not large.
  bool write_array_alongside() const {
    ParallelWriteArray policy = options_.parallel_write_array;
    if (policy == ParallelWriteArray::Auto) {
      const char* v = debug_env("STANLI_PARALLEL_WA");
      if (v && *v && std::string_view(v) != "auto")
        policy = std::string_view(v) == "1" || std::string_view(v) == "force"
                     ? ParallelWriteArray::Force
                     : ParallelWriteArray::Off;
    }
    // The pass dumper, the preparation trace and an execution trace record
    // on this thread only. A program this deep lowers on the large stack,
    // which the second thread does not have.
    if (policy == ParallelWriteArray::Off || !thread_safe_build() ||
        std::thread::hardware_concurrency() == 1 || lo_.dumper.enabled() ||
        lo_.prep.enabled() || execution_trace_active() ||
        p_.nesting > kInlineNesting)
      return false;
    if (policy == ParallelWriteArray::Force) return true;
    constexpr uint64_t kMinWork = 1000;
    constexpr uint64_t kMaxDataBytes = uint64_t{64} << 20;
    if (data_payload_bytes(lo_.td.env()) > kMaxDataBytes) return false;
    LoweringWork work(p_, lo_.int_env_data, lo_.td.env(), kMinWork);
    return work.of(p_.generate_quantities) >= kMinWork &&
           work.of(p_.log_prob) >= kMinWork;
  }

  struct Param {
    const mir::Stmt* stmt = nullptr;
    Lowering::ParamShape shape;
    SlotInfo si;
    int64_t offset = 0;
    // A tuple leaf whose free values are not one window of the block.
    std::vector<int32_t> gather;
    const mir::detail::TupleLeaf* leaf = nullptr;
  };

  // A tuple parameter's block of free values: CmdStan keeps each element
  // of an array of tuples together, the leaves of one element in order, so
  // a leaf's values are a gather from the block (Lowering::tuple_leaf_free).
  struct TupleLayout {
    int64_t start = 0;
    std::map<std::string, std::vector<int32_t>> gather;  // by leaf variable
  };

  void lay_out_tuple(const mir::detail::TupleLeaf& leaf,
                     const std::string& raw) {
    const std::vector<std::string>& names = lo_.tuples->leaves_of.at(leaf.base);
    CompiledModel::UncParam u;
    u.name = leaf.base;
    for (const std::string& name : names) {
      const mir::detail::TupleLeaf& other = lo_.tuples->leaves.at(name);
      if (!other.read_transform)
        lo_.fail(
            "the tuple parameter " + leaf.base + " has a leaf without a read",
            raw);
      const Lowering::ParamShape shape = lo_.param_shape(
          other.type, *other.read_transform, other.read_dims, raw);
      CompiledModel::UncParam::Leaf free;
      for (const mir::detail::TupleSlot& slot : other.path)
        free.path.emplace_back(slot.before, slot.component);
      free.dims = shape.raw_dims;
      free.len = shape.raw_len;
      free.transform = other.read_transform->kind;
      u.leaves.push_back(std::move(free));
    }
    TupleLayout layout;
    layout.start = n_unconstrained_;
    std::vector<std::vector<int32_t>> gathers(names.size());
    for (size_t k = 0; k < names.size(); ++k)
      gathers[k].resize((size_t)u.leaves[k].len);
    int64_t next = 0;
    u.for_each_element([&](size_t k, const std::vector<int64_t>& index) {
      const CompiledModel::UncParam::Leaf& free = u.leaves[k];
      const int64_t per = free.len / free.elements();
      int64_t element = 0;
      for (size_t d = 0; d < index.size(); ++d)
        element = element * free.dims[d] + index[d];
      for (int64_t j = 0; j < per; ++j)
        gathers[k][(size_t)(element * per + j)] = lo_.checked_immediate(
            layout.start + next++, "tuple parameter block");
    });
    u.len = next;
    for (size_t k = 0; k < names.size(); ++k)
      layout.gather[names[k]] = std::move(gathers[k]);
    param_names_.push_back(leaf.base);
    n_unconstrained_ += next;
    unc_params_.push_back(std::move(u));
    tuple_layouts_[leaf.base] = std::move(layout);
  }

  // The parameters in read order, from log_prob's top level, and the
  // layout of the unconstrained vector.
  void lay_out_parameters() {
    for (const mir::Stmt& s : p_.log_prob) {
      if (s.kind != mir::Stmt::Decl || !s.read_transform) continue;
      Param param;
      param.stmt = &s;
      param.shape =
          lo_.param_shape(s.decl_type, *s.read_transform, s.read_dims, s.raw);
      param.si = lo_.view_of(s.decl_type);
      if (lo_.sized_len(s.decl_type, nullptr, nullptr, s.decl_id) !=
          param.shape.con_len)
        lo_.fail("parameter view length does not match constrained storage",
                 s.raw);
      if (const mir::detail::TupleLeaf* leaf =
              lo_.tuples ? lo_.tuples->leaf(s.decl_id) : nullptr) {
        if (!tuple_layouts_.count(leaf->base)) lay_out_tuple(*leaf, s.raw);
        std::vector<int32_t> gather =
            tuple_layouts_.at(leaf->base).gather.at(s.decl_id);
        if ((int64_t)gather.size() != param.shape.raw_len)
          lo_.fail("tuple parameter leaf " + s.decl_id +
                       " reads a different number of free values than its "
                       "block holds",
                   s.raw);
        bool contiguous = true;
        for (size_t j = 1; j < gather.size() && contiguous; ++j)
          contiguous = gather[j] == gather[j - 1] + 1;
        param.offset = gather.empty() ? 0 : gather[0];
        if (!contiguous) param.gather = std::move(gather);
        param.leaf = leaf;
        params_[s.decl_id] = param;
        order_.push_back(s.decl_id);
        continue;
      }
      param.offset = n_unconstrained_;
      n_unconstrained_ += param.shape.raw_len;
      param_names_.push_back(s.decl_id);
      CompiledModel::UncParam u;
      u.name = s.decl_id;
      u.len = param.shape.raw_len;
      u.dims = param.shape.raw_dims;
      u.transform = s.read_transform->kind;
      unc_params_.push_back(std::move(u));
      params_[s.decl_id] = param;
      order_.push_back(s.decl_id);
    }
  }

  ir::ModelLowerOptions base_options(bool write_array) {
    ir::ModelLowerOptions o;
    o.funs = &lo_.fun_defs;
    o.in_write_array = write_array;
    o.include_jacobian = options_.include_jacobian;
    o.propto = lo_.td.propto_context();
    o.params_len = n_unconstrained_;
    if (!write_array) {
      o.reduce_sum.enabled = true;
#if defined(__EMSCRIPTEN__)
      o.reduce_sum.thread_safe = false;
#else
      o.reduce_sum.thread_safe = thread_safe_build();
#endif
      o.reduce_sum.threads = options_.reduce_sum_threads;
      o.reduce_sum.min_chunk_ns = options_.reduce_sum_min_chunk_ns;
      o.reduce_sum.max_chunks = options_.reduce_sum_max_chunks;
    }
    o.extern_int = [this](const mir::Expr& x, long* out) {
      if (!x.data_only) return false;
      auto evaluated = lo_.try_eval_pure(x);
      if (!evaluated || !evaluated->is_int || evaluated->i.size() != 1)
        return false;
      *out = evaluated->i[0];
      return true;
    };
    o.extern_real = [this](const mir::Expr& x, double* value) {
      auto evaluated = lo_.try_eval_pure(x);
      if (!evaluated || evaluated->is_int || evaluated->r.size() != 1)
        return false;
      *value = evaluated->r[0];
      return true;
    };
    o.extern_value = [this](const mir::Expr& x, ir::OuterValue* ov,
                            std::vector<double>* values) {
      const bool integer = x.unsized.leaf == mir::UnsizedLeaf::Int;
      if (!integer && x.unsized.leaf != mir::UnsizedLeaf::Real &&
          x.unsized.leaf != mir::UnsizedLeaf::Vector &&
          x.unsized.leaf != mir::UnsizedLeaf::RowVector &&
          x.unsized.leaf != mir::UnsizedLeaf::Matrix)
        return false;
      auto evaluated = lo_.try_eval_pure(x);
      if (!evaluated || evaluated->is_int != integer) return false;
      DataMap::Entry& en = *evaluated;
      if (integer) en.r.assign(en.i.begin(), en.i.end());
      const size_t depth = x.unsized.depth;
      const bool matrix = x.unsized.leaf == mir::UnsizedLeaf::Matrix;
      const size_t leaf_rank =
          integer || x.unsized.leaf == mir::UnsizedLeaf::Real ? 0
          : matrix                                            ? 2
                                                              : 1;
      if (en.dims.size() != depth + leaf_rank) return false;
      int64_t len = 1;
      for (int64_t d : en.dims) len *= d;
      if ((int64_t)en.r.size() != len) return false;
      *ov = ir::OuterValue{};
      ov->len = len;
      ov->is_int = integer;
      ov->static_var = false;
      ov->active = false;
      const ViewKind leaf =
          x.unsized.leaf == mir::UnsizedLeaf::Vector      ? ViewKind::Vector
          : x.unsized.leaf == mir::UnsizedLeaf::RowVector ? ViewKind::RowVector
          : matrix                                        ? ViewKind::Matrix
                                                          : ViewKind::Flat;
      if (matrix) {
        ov->rows = en.dims[depth];
        ov->cols = en.dims[depth + 1];
      }
      if (depth > 0) {
        ov->kind = ViewKind::Array;
        ov->leaf = leaf;
        ov->dims = en.dims;
      } else {
        ov->kind = leaf;
      }
      *values = graph_order(en, depth == 0 && matrix, depth > 0 && matrix);
      return true;
    };
    o.extern_ints = [this](const mir::Expr& x, std::vector<long>* values,
                           std::vector<int64_t>* dims) {
      if (!x.data_only || x.unsized.depth == 0 ||
          x.unsized.leaf != mir::UnsizedLeaf::Int)
        return false;
      auto evaluated = lo_.try_eval_pure(x);
      if (!evaluated || !evaluated->is_int ||
          evaluated->i.size() != evaluated->r.size())
        return false;
      values->assign(evaluated->i.begin(), evaluated->i.end());
      *dims = evaluated->dims;
      return true;
    };
    o.higher_order = [this](const mir::Expr& x, ir::RegionCalls& c,
                            ir::RegionValue* out) {
      return lo_.region_higher_order(x, c, out);
    };
    o.bind_data = [this](const std::string& name, ir::OuterValue* ov,
                         std::vector<double>* values) {
      DataMap::Entry* en = lo_.td.find(name);
      if (!en) return false;
      const auto dl = lo_.decls.find(name);
      if (en->r.empty() && dl == lo_.decls.end()) return false;
      SlotInfo si;
      if (dl != lo_.decls.end()) si = dl->second.si;
      const bool nested_matrix =
          is_array(si) && lo_.array_shape(si).leaf == ViewKind::Matrix;
      *values = graph_order(*en, is_matrix(si), nested_matrix);
      lo_.validate_view(si, (int64_t)values->size(), "data value ", name);
      *ov = outer_of_slot(lo_, si, (int64_t)values->size(), en->is_int, false);
      return true;
    };
    o.fold_results = [this](const mir::Stmt& s,
                            const std::vector<ir::OuterValue>& views,
                            std::vector<std::vector<double>>* values) {
      if (s.fn_args.size() != views.size()) return false;
      try {
        (void)lo_.td.exec(s);
      } catch (const std::exception&) {
        return false;
      }
      values->clear();
      bool ok = true;
      for (size_t k = 0; k < views.size(); ++k) {
        const std::string& name = s.fn_args[k].name;
        DataMap::Entry* en = lo_.td.find(name);
        if (!en) {
          ok = false;
          continue;
        }
        const ir::OuterValue& ov = views[k];
        const bool nested_matrix =
            ov.kind == ViewKind::Array && ov.leaf == ViewKind::Matrix;
        DataMap::Entry value = *en;
        if (value.is_int && value.r.size() != value.i.size())
          value.r.assign(value.i.begin(), value.i.end());
        values->push_back(
            graph_order(value, ov.kind == ViewKind::Matrix, nested_matrix));
        lo_.td_erase(name);
      }
      return ok;
    };
    o.read_param = [this, write_array](const mir::Stmt& s, ir::ParamRead* pr) {
      const auto found = params_.find(s.decl_id);
      if (found == params_.end()) return false;
      const Param& param = found->second;
      *pr = ir::ParamRead{};
      pr->offset = param.offset;
      pr->raw_len = param.shape.raw_len;
      pr->gather = param.gather;
      pr->con = outer_of_slot(lo_, param.si, param.shape.con_len, false,
                              !write_array);
      constrain_kernel(lo_, s, param.shape, write_array, pr);
      return true;
    };
    return o;
  }

  ir::ModelPasses passes() const {
    ir::ModelPasses mp;
    // Generated code runs a vectorized loop's whole-container ops faster
    // than it runs the scalar loop, so every build vectorizes.
    mp.vectorize_for_interp = true;
    mp.unique_rows = lo_.compile_options.unique_rows;
    mp.outline_parfor = lo_.compile_options.outline_parfor;
    mp.unique_row_stats = lo_.compile_options.unique_row_stats;
    return mp;
  }

  void lower_log_prob(CompiledModel& cm) {
    lo_.in_write_array = false;
    const ir::LowerResult r =
        ir::lower_mir_model(p_.log_prob, base_options(false), passes());
    if (!r.ok) throw CompileError("log_prob cannot be compiled: " + r.why);
    if (r.out_views.size() != order_.size())
      throw CompileError(
          "log_prob returned " + std::to_string(r.out_views.size()) +
          " parameters, expected " + std::to_string(order_.size()));
    ModelProgram mp;
    mp.add_slot(n_unconstrained_);
    for (size_t k = 0; k < order_.size(); ++k) {
      const Param& param = params_.at(order_[k]);
      const int slot = mp.add_slot(r.out_views[k].len);
      if (param.leaf) {
        // A tuple parameter's columns once its last leaf is read.
        Lowering::TupleBlock& block = lo_.tuple_blocks[param.leaf->base];
        block.constrained[order_[k]] = {slot, param.shape};
        if (block.constrained.size() ==
            lo_.tuples->leaves_of.at(param.leaf->base).size()) {
          std::swap(lo_.out.views, cm.views);
          std::swap(lo_.out.param_leaves, cm.param_leaves);
          lo_.out.unc_params = unc_params_;
          lo_.tuple_parameter_views(*param.leaf);
          std::swap(lo_.out.views, cm.views);
          std::swap(lo_.out.param_leaves, cm.param_leaves);
        }
        continue;
      }
      cm.param_leaves.push_back({(int)cm.views.size(),
                                 {},
                                 param.shape.raw_len,
                                 param.stmt->read_transform->kind,
                                 param.stmt->decl_id});
      cm.views.push_back(
          lo_.parameter_view(*param.stmt, slot, param.shape.con_len));
    }
    mp.parallel_blas = options_.parallel_blas;
    mp.jacobian_terms = r.jacobian_terms;
    mp.jacobian_omitted = r.jacobian_terms && !options_.include_jacobian;
    mp.program = r.program;
    cm.program = std::move(mp);
    cm.reduce_sum_fallbacks = r.reduce_sum_fallbacks;
    cm.reduce_sum_chunks = r.reduce_sum_chunks;
    cm.reduce_sum_notice = r.reduce_sum_notice;
    if (r.program && r.program->module)
      for (const ir::KernelSite& site : r.program->module->sites) {
        if (site.opcode == OP_PAR_FOR && site.udata) {
          const auto& pf = *static_cast<const ParForSpec*>(site.udata.get());
          if (pf.chunks > 1) cm.parfor_chunks.push_back(pf.chunks);
          continue;
        }
        const Kernel* k = find_kernel(site.opcode);
        if (!k || !k->row_cost) continue;
        const RowPlan plan =
            row_plan(k->row_cost(site.idata.data(), (int64_t)site.idata.size(),
                                 site.in_len.data(), site.n_in));
        if (plan.chunks > 1) cm.row_chunks.push_back(plan.chunks);
      }
  }

  // A section that cannot be lowered leaves log_prob usable: the model
  // keeps a write_array that names why (WriteArray::truncated), and the
  // drivers that write draws refuse it with that reason. Only a plain
  // CompileError, which says stanli lacks a construct, is kept; Stan Math
  // rejecting the values (StanMathCompileError) and any other error fail
  // compile_model as before.
  void lower_write_array(CompiledModel& cm) {
    try {
      lower_write_array_section(cm);
    } catch (const StanMathCompileError&) {
      throw;
    } catch (const CompileError& e) {
      static constexpr std::string_view kPrefix =
          "write_array cannot be compiled: ";
      std::string why = e.what();
      if (std::string_view(why).substr(0, kPrefix.size()) == kPrefix)
        why.erase(0, kPrefix.size());
      CompiledModel::WriteArray wa;
      wa.n_unconstrained = n_unconstrained_;
      wa.truncated = std::move(why);
      cm.write_array = std::move(wa);
    }
  }

  void lower_write_array_section(CompiledModel& cm) {
    // The solver hooks (region_higher_order) read this: generated
    // quantities take runtime solver controls and double callbacks.
    lo_.in_write_array = true;
    lo_.int_env["emit_transformed_parameters__"] = 1;
    lo_.int_env["emit_generated_quantities__"] = 1;
    ir::ModelLowerOptions o = base_options(true);
    o.write_columns = true;
    const ir::LowerResult r =
        ir::lower_mir_model(p_.generate_quantities, o, passes());
    if (!r.ok) throw CompileError("write_array cannot be compiled: " + r.why);
    CompiledModel::WriteArray wa;
    wa.n_unconstrained = n_unconstrained_;
    ModelProgram mp;
    mp.add_slot(n_unconstrained_);
    mir::OutputCursor cursor(p_.output_vars,
                             mir::detail::whole_leaf_tuples(lo_.tuples));
    std::optional<size_t> n_tp_start, n_gq_start;
    using Naming = CompiledModel::ParamView::Naming;
    for (const ir::WriteColumn& col : r.columns) {
      const int64_t len = col.view.len;
      const mir::detail::TupleLeaf* leaf = lo_.tuples && !col.base.empty()
                                               ? lo_.tuples->leaf(col.base)
                                               : nullptr;
      const mir::OutputVar* owner = cursor.take(
          leaf ? leaf->base : col.base,
          mir::detail::leaf_index(lo_.tuples, leaf), len,
          [&](const mir::OutputVar& var) {
            if (mir::detail::is_tuple(var.type))
              return mir::detail::output_parts(
                  lo_.tuples, var,
                  [&](const mir::Expr& d) { return lo_.eval_int(d); });
            return std::vector<int64_t>{
                lo_.sized_len(var.type, nullptr, nullptr, var.name)};
          });
      if (owner == nullptr)
        throw CompileError(
            "write_array cannot be compiled: FnWriteParam "
            "matches no output variable: " +
            col.raw);
      if (owner->block != mir::OutputVar::Block::Parameters && !n_tp_start)
        n_tp_start = wa.columns.size();
      if (owner->block == mir::OutputVar::Block::GeneratedQuantities &&
          !n_gq_start)
        n_gq_start = wa.columns.size();
      leaf = mir::detail::output_leaf(lo_.tuples, *owner, leaf, cursor.part());
      if (!leaf && mir::detail::is_tuple(owner->type))
        throw CompileError(
            "write_array cannot be compiled: cannot name a write of part of "
            "tuple " +
            owner->name);
      auto named = mir::detail::output_name(owner->name, leaf, col.index);
      if (!named)
        throw CompileError("write_array cannot be compiled: a column of " +
                           owner->name + " has no name");
      const int slot = mp.add_slot(len);
      CompiledModel::ParamView pv{std::move(named->name), slot, len};
      pv.variable = std::move(named->variable);
      pv.index = std::move(named->index);
      switch (col.naming) {
        case ir::WriteColumn::Naming::Scalar:
          pv.naming = Naming::Scalar;
          break;
        case ir::WriteColumn::Naming::Matrix:
          if (col.view.kind != ViewKind::Matrix)
            throw CompileError(
                "write_array cannot be compiled: FnWriteParam of a matrix "
                "with unknown shape: " +
                pv.name);
          pv.rows = col.view.rows;
          pv.naming = Naming::Matrix;
          break;
        case ir::WriteColumn::Naming::Container:
          pv.naming = Naming::Container;
          break;
      }
      wa.columns.push_back(std::move(pv));
    }
    wa.n_gq_start = n_gq_start.value_or(wa.columns.size());
    wa.n_tp_start = n_tp_start.value_or(wa.n_gq_start);
    mp.forward_only = true;
    mp.parallel_blas = options_.parallel_blas;
    mp.program = r.program;
    wa.program = std::move(mp);
    cm.write_array = std::move(wa);
  }

  Lowering& lo_;
  const mir::Program& p_;
  const CompileOptions& options_;
  std::map<std::string, Param> params_;
  std::map<std::string, TupleLayout> tuple_layouts_;
  std::vector<std::string> order_;
  std::vector<std::string> param_names_;
  std::vector<CompiledModel::UncParam> unc_params_;
  int64_t n_unconstrained_ = 0;
};

}  // namespace

CompiledModel lower_direct(Lowering& lo, const mir::Program& p,
                           const CompileOptions& options) {
  for (const auto& f : p.fun_defs) lo.fun_defs[mir::function_key(f)] = &f;
  lo.tuples = p.tuples.get();
  lo.bind_data(p);
  DirectHost host(lo, p, options);
  CompiledModel cm = host.run();
  cm.transformed_data_draws = lo.out.transformed_data_draws;
  return cm;
}

}  // namespace lower_detail
}  // namespace stanli
