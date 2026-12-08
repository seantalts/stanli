#include "lower_internal.hpp"
#include <stanli/constfold.hpp>
#include <stanli/debug_switch.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/stanlir_parfor.hpp>
#include <stanli/detail/input_ranges.hpp>
#include <stanli/threading.hpp>

namespace stanli {
namespace lower_detail {

// map_rect checks that the three job arrays have matching OUTER sizes and
// returns an empty vector before touching the shared parameters or the UDF
// when that size is zero.  This is the one map_rect case which needs no
// runtime callback at all (and is exercised by stanc3's mother model).
// Nonempty calls deliberately keep falling through to the unsupported
// function diagnostic.
std::optional<Lowering::Val> Lowering::lower_empty_map_rect(
    const mir::Expr& e, CallArguments& actuals) {
  if (e.name != "map_rect") return std::nullopt;
  if (actuals.size() != 5)
    fail(
        "map_rect: expected function, shared parameters, job parameters, "
        "real data, and integer data",
        e.raw);

  // A non-variable shared-parameter expression still has to be evaluated
  // before map_rect can take its empty-job return.  Plain zero-length
  // locals have no materialized slot, so their declared view is enough.
  SlotInfo shared_si;
  const mir::Expr& shared_expr = actuals.at(1).expr();
  if (shared_expr.kind == mir::Expr::Var) {
    auto declared = decls.find(shared_expr.name);
    if (declared != decls.end()) shared_si = declared->second.si;
  }
  if (!is_vector(shared_si)) shared_si = actuals.at(1).value().si;
  if (!is_vector(shared_si))
    fail("map_rect: shared parameters are not a vector", e.raw);

  // A default-initialized zero-length local has declaration geometry but
  // no scope value: there are no elements to initialize or materialize.
  // map_rect does not read it on this branch, so consult decls before
  // asking lower_expr for a slot (mother's `tmp2` has exactly this form).
  SlotInfo job_si;
  const mir::Expr& job_expr = actuals.at(2).expr();
  if (job_expr.kind == mir::Expr::Var) {
    auto declared = decls.find(job_expr.name);
    if (declared != decls.end()) job_si = declared->second.si;
  }
  if (!is_array(job_si)) job_si = actuals.at(2).value().si;
  if (!is_array(job_si)) return std::nullopt;
  const ArrayShape& job_shape = array_shape(job_si);
  const size_t job_outer =
      job_shape.dims.size() - (size_t)leaf_rank(job_shape.leaf);
  if (job_shape.leaf != ViewKind::Vector || job_outer != 1 ||
      job_shape.dims.front() != 0)
    return std::nullopt;

  Val real_data = actuals.at(3).value();
  Val int_data = actuals.at(4).value();
  if (!is_array(real_data.si) || !is_array(int_data.si))
    fail("map_rect: job data arguments are not arrays", e.raw);
  const ArrayShape& real_shape = array_shape(real_data.si);
  const ArrayShape& int_shape = array_shape(int_data.si);
  if (real_shape.leaf != ViewKind::Flat || int_shape.leaf != ViewKind::Flat ||
      real_shape.dims.size() != 2 || int_shape.dims.size() != 2)
    fail("map_rect: job data arguments do not have two array dimensions",
         e.raw);
  if (real_shape.dims.front() != 0 || int_shape.dims.front() != 0)
    fail("map_rect: job parameters and job data sizes do not match", e.raw);
  if (e.unsized.leaf != mir::UnsizedLeaf::Vector || e.unsized.depth != 0)
    fail("map_rect: result is not a vector", e.raw);

  SlotInfo si = view_of(e.unsized);
  si.param_free = true;
  const int slot = add_slot(0, false);
  out.fills.emplace_back(slot, std::vector<double>{});
  return Val{slot, false, si, owning_layout(si)};
}
mir::Expr Lowering::slice_bound_literal(int64_t value, const std::string& raw) {
  if (value > std::numeric_limits<int32_t>::max())
    fail("reduce_sum: slice bound exceeds the Stan integer range", raw);
  mir::Expr literal;
  literal.kind = mir::Expr::LitInt;
  literal.lit_i = static_cast<long>(value);
  literal.lit = static_cast<double>(value);
  literal.unsized = {0, mir::UnsizedLeaf::Int};
  literal.data_only = true;
  literal.raw = raw;
  return literal;
}
namespace {
// A child's read-only fill this long or longer is shared between chains
// (try_lower_parallel_reduce_sum). Shorter ones cost less to copy than to
// bind; the reduction kernel borrows imports from the same length.
constexpr size_t kSharedFillMin = 64;
constexpr double kNsPerRegionInstruction = 0.3;
constexpr double kNsPerElement = 0.8;

// The ops that one forward evaluation of the program's plain function can
// run, other than constants and yields: its body and every region nested in
// it, each counted once.
double forward_ops(const ir::StanLirProgram& program) {
  const ir::Module& m = *program.module;
  const uint32_t body = m.functions.at(program.plain_fn).body;
  double count = 0;
  std::vector<uint32_t> regions{body};
  while (!regions.empty()) {
    const uint32_t r = regions.back();
    regions.pop_back();
    for (uint32_t at : m.regions.at(r).ops) {
      const ir::Op& op = m.ops[at];
      // Constants are laid out once; a yield only names values.
      if (op.kind != ir::OpKind::Const && op.kind != ir::OpKind::Yield)
        count += 1;
      for (uint32_t k = 0; k < op.n_regions; ++k)
        regions.push_back(op.first_region + k);
    }
  }
  return count;
}

double reduce_sum_work_ns(const Graph& graph, size_t begin, size_t end) {
  double ns = 0;
  for (size_t i = begin; i < end; ++i) {
    const Op& op = graph.ops[i];
    if (op.opcode == OP_REGION_MAP && op.udata) {
      const auto& island = *static_cast<const SlrIsland*>(op.udata);
      ns += kNsPerRegionInstruction * double(island.trips) *
            forward_ops(*island.program);
      continue;
    }
    int64_t elements = std::max<int64_t>(1, graph.slots[size_t(op.out)].len);
    const bool routing = op.opcode == OP_INDEX || op.opcode == OP_SLICE ||
                         op.opcode == OP_SLICE_STRIDED ||
                         op.opcode == OP_GATHER;
    if (!routing)
      for (int k = 0; k < op.n_in; ++k)
        elements = std::max(elements, graph.slots[size_t(op.in[k])].len);
    ns += kNsPerElement * double(elements);
  }
  return ns;
}
}  // namespace

// Only publish after every child has lowered and passed the fixed-range proof.
// The ordinary UDF binder has already evaluated arguments and validation once;
// refusal therefore proceeds with that exact same binding and parent graph.
//
// Nothing here reads the thread count. The partition, every refusal and
// every child depend only on the call, its data and the compile options
// that do not name threads, so a model lowers to the same program for any
// threads_per_chain, and a chain's draws do not depend on it: one thread
// runs the same children in chunk order (stanlir_parfor.hpp).
std::optional<Lowering::Val> Lowering::try_lower_parallel_reduce_sum(
    const mir::Expr& call, const std::vector<UdfBinding>& binds, int64_t count,
    int64_t grain, bool fixed_partition) {
  const auto refuse = [&](const std::string& reason) -> std::optional<Val> {
    const std::string note = call.name + ": " + reason;
    if (std::find(out.reduce_sum_fallbacks.begin(),
                  out.reduce_sum_fallbacks.end(),
                  note) == out.reduce_sum_fallbacks.end())
      out.reduce_sum_fallbacks.push_back(note);
    return std::nullopt;
  };
#if !defined(STAN_THREADS) || defined(__EMSCRIPTEN__)
  // Such a build only ever runs one thread per chain.
  if (compile_options.reduce_sum_threads <= 1) return std::nullopt;
  return refuse("within-chain workers require a TLS-safe native build");
#endif
  if (in_reduce_sum_child) return refuse("nested within a retained reduce_sum");
  if (region_current || in_write_array)
    return refuse("retained control-flow or write-array context");
  if (count <= 1) return refuse("slice has at most one element");
  if (grain <= 0) return refuse("grainsize is not a known positive integer");
  if (fun_effectful(mir::function_key(call)))
    return refuse("callback has observable effects");
  // reduce_sum_static: chunks of exactly the grainsize, as Stan specifies.
  // reduce_sum leaves the partition to the implementation:
  // parfor_partition, capped by the work estimate below and by
  // reduce_sum_max_chunks.
  const auto dynamic_chunks = [&](int64_t cap) {
    return std::min<int64_t>(ir::parfor_partition(count, grain, cap).chunks,
                             compile_options.reduce_sum_max_chunks);
  };
  int64_t chunks = fixed_partition ? 1 + (count - 1) / grain
                                   : dynamic_chunks(ir::kParForMaxChunks);
  if (chunks <= 1) return refuse("grainsize selects one chunk");
  if (chunks > compile_options.reduce_sum_max_chunks)
    return refuse("partition exceeds reduce_sum_max_chunks");
  auto spec = std::make_shared<ReduceSumSpec>();
  const auto data_fill =
      [&](const UdfBinding& bind) -> const std::vector<double>* {
    if (!bind.data || bind.v.autodiff) return nullptr;
    const int slot = bind.v.slot;
    for (const auto& op : g.ops)
      if (op.out == slot || op.out2 == slot) return nullptr;
    for (auto it = out.fills.rbegin(); it != out.fills.rend(); ++it)
      if (it->first == slot)
        return it->second.size() == size_t(g.slots[slot].len) ? &it->second
                                                              : nullptr;
    return nullptr;
  };
  std::vector<Val> inputs;
  std::map<int, int> parent_index, shared_index;
  for (const auto& bind : binds) {
    if (bind.is_int) continue;
    if (!bind.v.runtime_dims.empty() || bind.v.slot < 0)
      return refuse("argument has runtime geometry");
    if (shared_index.count(bind.v.slot)) continue;
    auto found = parent_index.find(bind.v.slot);
    if (found == parent_index.end()) {
      if (const auto* fill = data_fill(bind)) {
        shared_index[bind.v.slot] = static_cast<int>(spec->blocks.size());
        spec->blocks.push_back(*fill);
        continue;
      }
      parent_index[bind.v.slot] = static_cast<int>(inputs.size());
      inputs.push_back(bind.v);
    } else {
      auto& value = inputs[found->second];
      value.autodiff |= bind.v.autodiff;
      value.si.param_free &= bind.v.si.param_free;
    }
  }
  bool active = false, param_free = true;
  std::string chunk_refusal;
  const auto lower_chunk =
      [&](int64_t chunk, int64_t total) -> std::optional<ReduceSumSpec::Child> {
    try {
      const ir::ParForPartition partition{count, total};
      const int64_t first =
          fixed_partition ? chunk * grain : partition.begin(chunk);
      const int64_t last = fixed_partition ? std::min(count, first + grain)
                                           : partition.end(chunk);
      // The partial sum sees only its arguments, bound below, so the chunk
      // needs none of the caller's names or data.
      const std::set<std::string> no_names;
      Lowering trial = fork_region_trial(&no_names);
      trial.compile_options.reduce_sum_threads = 1;
      trial.in_reduce_sum_child = true;
      trial.structured_policy = StructuredMode::Off;
      std::vector<int> imported;
      for (const auto& input : inputs)
        imported.push_back(
            trial.add_slot(g.slots[input.slot].len, input.autodiff));
      std::map<int, int> shared_local;
      for (const auto& [parent_slot, block] : shared_index) {
        const int local = trial.add_slot(g.slots[parent_slot].len, false);
        trial.out.fills.emplace_back(local, spec->blocks[size_t(block)]);
        shared_local[parent_slot] = local;
      }
      mir::Expr invocation = call;
      for (size_t i = 0; i < binds.size(); ++i) {
        if (i == 1 || i == 2 || binds[i].is_int) {
          invocation.args[i] = slice_bound_literal(i == 1   ? first + 1
                                                   : i == 2 ? last
                                                            : binds[i].iv,
                                                   call.raw);
          continue;
        }
        Val value = binds[i].v;
        const auto view = shared_local.find(value.slot);
        value.slot = view != shared_local.end()
                         ? view->second
                         : imported.at(parent_index.at(value.slot));
        const std::string name =
            "(reduce_sum argument " + std::to_string(i) + ")";
        trial.scope[name] = value;
        trial.decls[name] =
            DeclView{trial.g.slots[value.slot].len, value.autodiff, value.si};
        if (binds[i].data) {
          trial.td.env()[name] = *binds[i].data;
          trial.observe(value, *binds[i].data);
        }
        auto arg = call.args[i];
        arg.kind = mir::Expr::Var;
        arg.name = name;
        arg.args.clear();
        if (i == 0) {
          mir::Expr range;
          range.kind = mir::Expr::IndexBetween;
          range.args = {slice_bound_literal(first + 1, call.raw),
                        slice_bound_literal(last, call.raw)};
          mir::Expr sliced = arg;
          sliced.kind = mir::Expr::Indexed;
          sliced.args = {arg, range};
          arg = std::move(sliced);
        }
        invocation.args[i] = std::move(arg);
      }
      const Val result = trial.lower_call_udf(invocation);
      if (!trial.target_terms.empty() || !trial.jac_slots.empty() ||
          trial.g.slots[result.slot].len != 1) {
        chunk_refusal =
            "callback changes target/Jacobian state or returns a nonscalar";
        return std::nullopt;
      }
      active |= result.autodiff;
      param_free &= result.si.param_free;
      // The shared data is known now, so an op that reads only it and
      // literals computes the same value on every evaluation: a chunk's rows
      // of a data matrix (Xc[start:end]), say, which the chunk would
      // otherwise gather on every forward. Fold those ops. Imports are
      // runtime values, not fills, so they count as live while the fold
      // decides what is constant; the passes below then run without it.
      {
        std::vector<int> marked;
        for (const int slot : imported)
          if (!trial.g.slots[size_t(slot)].is_param) {
            trial.g.slots[size_t(slot)].is_param = true;
            marked.push_back(slot);
          }
        const ScopeExit unmark{[&] {
          for (const int slot : marked)
            trial.g.slots[size_t(slot)].is_param = false;
        }};
        const_fold(trial.g, trial.out.fills, {result.slot});
      }
      // Roots stay addressable through these ordinary graph passes. Opaque
      // fallback programs and stateful kernels conservatively refuse below.
      trial.run_passes({result.slot}, Lowering::kCallbackPasses);
      trial.g.result_slot = result.slot;
      std::vector<detail::Import> parameter_map;
      std::vector<int64_t> offsets;
      std::string reason;
      if (!detail::compact_imports(trial.g, trial.out.fills, parameter_map,
                                   &offsets, &reason)) {
        chunk_refusal = reason;
        return std::nullopt;
      }
      ReduceSumSpec::Child child;
      for (size_t i = 0; i < imported.size(); ++i)
        if (trial.g.slots[imported[i]].len)
          child.imports.push_back(
              {imported[i], static_cast<int>(i), offsets[imported[i]]});
      std::set<int> view_slots;
      for (const auto& [parent_slot, block] : shared_index) {
        const int local = shared_local.at(parent_slot);
        view_slots.insert(local);
        if (trial.g.slots[local].len)
          child.shared.push_back({local, block, offsets[local]});
      }
      // A large fill that no op writes is data the chunk only reads, such
      // as the rows that the fold above gathered. Keep it in the spec's
      // blocks, which every chain's copy of the child borrows, instead of a
      // fill that each executor copies into its own arena.
      std::vector<char> written(trial.g.slots.size(), 0);
      for (const auto& op : trial.g.ops) {
        if (op.out >= 0) written[size_t(op.out)] = 1;
        if (op.out2 >= 0) written[size_t(op.out2)] = 1;
      }
      for (auto& fill : trial.out.fills) {
        if (view_slots.count(fill.first)) continue;
        if (fill.second.size() >= kSharedFillMin &&
            !written[size_t(fill.first)] && fill.first != trial.g.result_slot) {
          child.shared.push_back(
              {fill.first, static_cast<int>(spec->blocks.size()), 0});
          spec->blocks.push_back(std::move(fill.second));
          continue;
        }
        child.fills.push_back(std::move(fill));
      }
      child.graph = std::move(trial.g);
      return child;
    } catch (const CompileError& error) {
      chunk_refusal = std::string("child lowering: ") + error.what();
      return std::nullopt;
    }
  };
  auto first_child = lower_chunk(0, chunks);
  if (!first_child) return refuse(chunk_refusal);
  if (compile_options.reduce_sum_min_chunk_ns > 0) {
    const double min_ns = double(compile_options.reduce_sum_min_chunk_ns);
    const double chunk_ns = reduce_sum_work_ns(first_child->graph, 0,
                                               first_child->graph.ops.size());
    const int64_t affordable =
        fixed_partition
            ? (chunk_ns >= min_ns ? chunks : 0)
            : std::min<int64_t>(chunks, int64_t(chunk_ns * chunks / min_ns));
    if (affordable < 2)
      return refuse("estimated work is below the dispatch cost (" +
                    std::to_string(int64_t(chunk_ns * chunks / 1000)) +
                    " us for the slice)");
    // Fewer, longer chunks for cheap work, but none longer than
    // kParForMaxChunkLen.
    const int64_t affordable_chunks =
        fixed_partition ? chunks : dynamic_chunks(affordable);
    if (affordable_chunks != chunks) {
      chunks = affordable_chunks;
      first_child = lower_chunk(0, chunks);
      if (!first_child) return refuse(chunk_refusal);
    }
  }
  spec->children.push_back(std::move(*first_child));
  for (int64_t chunk = 1; chunk < chunks; ++chunk) {
    auto child = lower_chunk(chunk, chunks);
    if (!child) return refuse(chunk_refusal);
    spec->children.push_back(std::move(*child));
  }
  std::vector<int> block_map(spec->blocks.size(), -1);
  for (const auto& child : spec->children)
    for (const auto& view : child.shared) block_map[size_t(view.block)] = 0;
  std::vector<std::vector<double>> kept_blocks;
  for (size_t i = 0; i < block_map.size(); ++i)
    if (block_map[i] == 0) {
      block_map[i] = static_cast<int>(kept_blocks.size());
      kept_blocks.push_back(std::move(spec->blocks[i]));
    }
  spec->blocks = std::move(kept_blocks);
  for (auto& child : spec->children)
    for (auto& view : child.shared) view.block = block_map[size_t(view.block)];
  // Drop unneeded operand bindings; argument evaluation has already happened.
  std::vector<bool> used(inputs.size(), false);
  for (const auto& child : spec->children)
    for (const auto& in : child.imports) used[in.input] = true;
  std::vector<int> remap(inputs.size(), -1);
  std::vector<Val> live;
  for (size_t i = 0; i < inputs.size(); ++i)
    if (used[i]) {
      remap[i] = static_cast<int>(live.size());
      live.push_back(inputs[i]);
    }
  for (auto& child : spec->children)
    for (auto& in : child.imports) in.input = remap[in.input];
  // No semantic refusal after this point. Allocation failure aborts
  // compilation.
  if (live.size() > 6) {
    const size_t packed_count = live.size() - 5;
    std::vector<int64_t> offsets(packed_count, 0);
    Val packed = live[0];
    int64_t length = g.slots[packed.slot].len;
    for (size_t i = 1; i < packed_count; ++i) {
      offsets[i] = length;
      if (g.slots[live[i].slot].len >
          std::numeric_limits<int64_t>::max() - length)
        throw std::length_error("reduce_sum packed input size overflow");
      length += g.slots[live[i].slot].len;
      packed = emit_value(OP_CONCAT2, {packed, live[i]}, length);
    }
    for (auto& child : spec->children)
      for (auto& in : child.imports) {
        if (size_t(in.input) < packed_count) {
          in.offset += offsets[in.input];
          in.input = 0;
        } else
          in.input -= static_cast<int>(packed_count - 1);
      }
    live.erase(live.begin(), live.begin() + packed_count);
    live.insert(live.begin(), packed);
  }
  std::vector<int> slots;
  for (const auto& in : live) slots.push_back(in.slot);
  Val result = emit_raw(OP_REDUCE_SUM, slots, 1, view_of(call.unsized));
  result.autodiff = active;
  result.si.param_free = param_free;
  g.ops.back().udata = spec.get();
  g.udata_pool.push_back(std::move(spec));
  return result;
}
// reduce_sum(f, sliced, grainsize, shared...) sums f over the terms of a
// partition of `sliced`, and its contract is that the partition is
// unobservable: the terms must sum to the same value however the slice is
// cut. Stan Math without STAN_THREADS takes that freedom to its limit and
// makes exactly one call over the whole slice, returning zero for an empty
// one (prim/functor/reduce_sum.hpp). This remains Stanli's default and
// conservative fallback. Opt-in native compilation may retain independently
// lowered, compact children after the generic shape/effect checks above.
//
// Written out, the call is an ordinary user-function call, so this rewrites
// it to f(sliced, 1, size(sliced), shared...) and hands that to the
// inliner, which already owns argument binding, propto threading, and the
// data-only formal rules.
Lowering::Val Lowering::lower_reduce_sum(const mir::Expr& e,
                                         CallArguments& actuals) {
  if (actuals.size() < 3)
    fail(
        "reduce_sum: expected a partial-sum function, a sliced argument, "
        "and a grainsize",
        e.raw);
  const mir::Expr& partial_expr = actuals.at(0).expr();
  if (partial_expr.kind != mir::Expr::Var)
    fail("reduce_sum: the partial-sum argument is not a function name", e.raw);
  if (e.unsized.depth != 0 || e.unsized.leaf != mir::UnsizedLeaf::Real)
    fail("reduce_sum: result is not a real", e.raw);

  Val slice = actuals.at(1).value();
  if (!is_array(slice.si))
    fail("reduce_sum: the sliced argument is not an array", e.raw);
  // Evaluating grainsize and checking positivity are observable even
  // when this call keeps the whole-slice serial lowering. Do not swallow a
  // failed compile-time probe or execute effectful expressions while lowering.
  // Keep pure data integer operations on the interpreter path: operations
  // such as divide(int, int) need not have a runtime graph kernel. Failed
  // folding still lowers (or refuses) the expression; it never drops it.
  const auto folded_grainsize = actuals.at(2).try_fold();
  const Val grainsize =
      folded_grainsize ? *folded_grainsize : actuals.at(2).value();
  const mir::Expr& grainsize_expr = actuals.at(2).expr();
  if (grainsize_expr.unsized.depth != 0 ||
      grainsize_expr.unsized.leaf != mir::UnsizedLeaf::Int ||
      !is_scalar(grainsize))
    fail("reduce_sum: grainsize is not an integer scalar", e.raw);
  const auto check_grainsize = [&] {
    auto spec = std::make_shared<BoundCheckSpec>();
    spec->name = "reduce_sum grainsize";
    spec->bound_is_scalar = true;
    spec->shapes_match = true;
    (void)emit_value(OP_CHECK_LOWER, {grainsize, constant(1.0)}, 1);
    g.ops.back().udata = spec.get();
    g.udata_pool.push_back(std::move(spec));
  };
  const int64_t n = array_shape(slice.si).dims.front();
  if (n == 0) {
    if (thread_safe_build())
      out.reduce_sum_fallbacks.push_back("reduce_sum: empty slice");
    // C++ evaluates shared arguments before reduce_sum can return zero.
    // Only the partial-sum body is skipped for an empty slice.
    for (size_t i = 3; i < actuals.size(); ++i) (void)actuals.at(i).value();
    check_grainsize();
    return constant(0.0);
  }

  const bool propto = partial_expr.fn_propto;
  const std::string& base = partial_expr.name;
  const std::vector<mir::UnsizedView> views = mir::reduce_sum_partial_views(e);
  const mir::FunDef* f = mir::find_function(fun_defs, partial_expr);
  if (f == nullptr)
    fail("reduce_sum: unknown partial-sum function " + base, e.raw);
  if (f->arg_views.size() != views.size())
    fail("reduce_sum: " + base + " takes " +
             std::to_string(f->arg_views.size()) +
             " arguments, but reduce_sum calls it with " +
             std::to_string(views.size()),
         e.raw);
  if (f->arg_views[1].depth != 0 ||
      f->arg_views[1].leaf != mir::UnsizedLeaf::Int ||
      f->arg_views[2].depth != 0 ||
      f->arg_views[2].leaf != mir::UnsizedLeaf::Int)
    fail("reduce_sum: " + base + " must take the two slice bounds as integers",
         e.raw);

  // Bind the lowered slice under a name no Stan identifier can collide
  // with, so the rewritten call can name it instead of lowering the slice
  // expression a second time. resolve_overloads borrows Stan's syntax for
  // the same purpose.
  const std::string bound =
      "(reduce_sum slice " + std::to_string(reduce_sum_slices++) + ")";
  bind_synthetic(bound, slice,
                 DeclView{g.slots[slice.slot].len, slice.autodiff, slice.si,
                          false, false});

  mir::Expr call;
  call.kind = mir::Expr::FunApp;
  call.fn_lib = mir::Expr::Lib::UserDefined;
  call.name = f->name;
  call.fn_overload = f->overload;
  // lower_call_udf reads this exactly as CmdStan reads the generated
  // functor's propto__ argument: an `_lupdf` functor inherits the caller's
  // normalization, an `_lpdf` one forces the normalized density.
  call.fn_propto = propto;
  call.unsized = e.unsized;
  call.data_only = e.data_only;
  call.raw = e.raw;
  call.args.reserve(views.size());
  mir::Expr sliced;
  sliced.kind = mir::Expr::Var;
  sliced.name = bound;
  const mir::Expr& slice_expr = actuals.at(1).expr();
  sliced.unsized = slice_expr.unsized;
  sliced.data_only = slice_expr.data_only;
  sliced.raw = slice_expr.raw;
  call.args.push_back(std::move(sliced));
  call.args.push_back(slice_bound_literal(1, e.raw));
  call.args.push_back(slice_bound_literal(n, e.raw));
  for (size_t i = 3; i < actuals.size(); ++i)
    call.args.push_back(actuals.at(i).expr());

  const bool could_thread =
      compile_options.reduce_sum_threads <= 1 && thread_safe_build() &&
      out.reduce_sum_notice.empty() && !region_current && !in_write_array &&
      !in_reduce_sum_child && n > 1 && !fun_effectful(mir::function_key(*f));
  const size_t first_op = g.ops.size();

  Val result{-1, false, {}};
  {
    const ScopeExit unbind{[&] {
      scope.erase(bound);
      decls.erase(bound);
    }};
    int64_t grain = 0;
    if (folded_grainsize && !region_current && !in_write_array) {
      const auto* observed = observation(*folded_grainsize);
      if (observed && observed->r.size() == 1 && observed->r[0] >= 1 &&
          observed->r[0] <= std::numeric_limits<int32_t>::max())
        grain = static_cast<int64_t>(observed->r[0]);
    }
    result = lower_call_udf(
        call, check_grainsize,
        [&](const std::vector<UdfBinding>& binds) -> std::optional<Val> {
          return try_lower_parallel_reduce_sum(call, binds, n, grain,
                                               e.name == "reduce_sum_static");
        });
  }
  if (could_thread && first_op < g.ops.size() &&
      g.ops.back().opcode == OP_REDUCE_SUM && g.ops.back().out == result.slot) {
    const auto& spec = *static_cast<const ReduceSumSpec*>(g.ops.back().udata);
    out.reduce_sum_notice =
        "reduce_sum over " + std::to_string(n) + " elements runs its " +
        std::to_string(spec.children.size()) +
        " chunks on one thread; threads_per_chain above 1 may run them "
        "across cores with the same results";
  } else if (could_thread && first_op <= g.ops.size() &&
             reduce_sum_work_ns(g, first_op, g.ops.size()) >=
                 2.0 * double(compile_options.reduce_sum_min_chunk_ns)) {
    out.reduce_sum_notice = "reduce_sum over " + std::to_string(n) +
                            " elements runs on one thread; threads_per_chain "
                            "above 1 may split it across cores";
  }
  return result;
}
// The deprecated algebra_solver interfaces (Powell and Newton):
//
//   algebra_solver(f, x, y, x_r, x_i[, rel_tol, f_tol, max_steps])
//
// x is an initial guess.  It influences which root is selected but legacy
// Stan Math intentionally returns value_type_t<y>, so only y participates
// in autodiff.  Keep x as a graph input for values while stamping the op's
// activity and result scalar type from y alone.
Lowering::Val Lowering::lower_quadrature_fn(const mir::Expr& e,
                                            CallArguments& actuals) {
  if (in_write_array) {
    const auto meta = mir::quadrature_call(e.name);
    if (meta && (meta->legacy ? e.args.size() == 7 : meta->with_tolerance)) {
      const size_t begin = meta->legacy ? 6 : 3;
      const size_t end = meta->legacy ? 7 : 6;
      for (size_t k = begin; k < end; ++k)
        if (needs_runtime_value(e.args[k])) return lower_program_expression(e);
    }
  }
  const auto call = mir::quadrature_call(e.name);
  if (!call) fail(e.name + ": missing quadrature metadata", e.raw);
  if (e.unsized.depth != 0 || e.unsized.leaf != mir::UnsizedLeaf::Real)
    fail(e.name + ": result must be a real", e.raw);

  size_t callback_end = actuals.size();
  if (call->legacy) {
    if (actuals.size() != 6 && actuals.size() != 7)
      fail(e.name + ": expected 6 or 7 arguments", e.raw);
    callback_end = 6;
  } else if (call->with_tolerance) {
    if (actuals.size() < 6)
      fail(e.name + ": expected controls followed by callback arguments",
           e.raw);
  } else if (actuals.size() < 3) {
    fail(e.name + ": expected callback and integration bounds", e.raw);
  }
  if (e.args[0].kind != mir::Expr::Var)
    fail(e.name + ": integrand is not a function name", e.raw);

  std::vector<mir::UnsizedView> views{{0, mir::UnsizedLeaf::Real},
                                      {0, mir::UnsizedLeaf::Real}};
  for (size_t i = call->callback_args_begin; i < callback_end; ++i)
    views.push_back(e.args[i].unsized);
  const mir::FunDef* integrand = mir::find_function(fun_defs, e.args[0]);
  if (!integrand) fail(e.name + ": unknown integrand " + e.args[0].name, e.raw);

  auto spec = std::make_shared<QuadratureSpec>();
  spec->adopt(fun_defs);
  spec->callback_name = mir::function_key(*integrand);
  spec->method = call->method;
  if (call->legacy && actuals.size() == 7) {
    spec->relative_tolerance =
        actuals.at(6).require_constant_reals("quadrature tolerance").at(0);
  } else if (call->with_tolerance) {
    spec->relative_tolerance =
        actuals.at(3)
            .require_constant_reals("quadrature relative tolerance")
            .at(0);
    spec->absolute_tolerance =
        actuals.at(4)
            .require_constant_reals("quadrature absolute tolerance")
            .at(0);
    spec->max_steps = static_cast<int>(
        actuals.at(5).require_constant_int("quadrature maximum steps"));
  }

  std::vector<Val> active = pack_callback_arguments<Val>(
      *spec, e.args, call->callback_args_begin, callback_end,
      [&](size_t i, RhsArg& binding) {
        Val value = actuals.at(i).value();
        if (e.args[i].unsized.depth)
          binding.dims = logical_shape(value, "callback array");
        if (value.si.kind == ViewKind::Matrix) {
          binding.rows = value.si.rows;
          binding.cols = value.si.cols;
        }
        if (g.slots[value.slot].len > std::numeric_limits<int>::max())
          fail(e.name + ": callback argument is too large", e.raw);
        return std::make_pair(value, static_cast<int>(g.slots[value.slot].len));
      },
      [&](size_t i, RhsArg& binding) {
        const auto& values =
            actuals.at(i).require_constant_reals("quadrature data argument");
        if (e.args[i].unsized.depth == 0 &&
            e.args[i].unsized.leaf == mir::UnsizedLeaf::Matrix) {
          const auto* entry = actuals.at(i).pure_value();
          const auto dims = entry && entry->dims.size() == 2
                                ? entry->dims
                                : logical_shape(actuals.at(i).value(),
                                                "matrix callback argument");
          binding.rows = dims.at(0);
          binding.cols = dims.at(1);
        }
        if (e.args[i].unsized.depth) {
          const auto* entry = actuals.at(i).pure_value();
          binding.dims =
              entry && !entry->dims.empty()
                  ? entry->dims
                  : logical_shape(actuals.at(i).value(), "callback array");
          return graph_container_order(values, binding.dims,
                                       e.args[i].unsized.depth);
        }
        return std::vector<double>(values.begin(), values.end());
      },
      [&](size_t i, RhsArg& binding) -> std::optional<std::vector<int>> {
        if (in_write_array && needs_runtime_value(e.args[i]))
          return std::nullopt;
        const auto& values =
            actuals.at(i).require_constant_ints("quadrature integer argument");
        if (e.args[i].unsized.depth) {
          const auto* entry = actuals.at(i).pure_value();
          binding.dims = entry && !entry->dims.empty()
                             ? entry->dims
                             : logical_shape(actuals.at(i).value(),
                                             "callback integer array");
        }
        return std::vector<int>(values.begin(), values.end());
      },
      [&](const std::string& message) { fail(e.name + ": " + message, e.raw); },
      in_write_array);

  Val theta = constant(0.0);  // unread placeholder when there are no params
  spec->parameter_count = 0;
  if (!active.empty()) {
    theta = active.front();
    spec->parameter_count = static_cast<int>(g.slots[theta.slot].len);
    for (size_t i = 1; i < active.size(); ++i) {
      const int64_t add = g.slots[active[i].slot].len;
      if (add > std::numeric_limits<int>::max() - spec->parameter_count)
        fail(e.name + ": active callback arguments are too large", e.raw);
      theta = emit_value(OP_CONCAT2, {theta, active[i]},
                         spec->parameter_count + add);
      spec->parameter_count += static_cast<int>(add);
    }
  }
  compile_callback_program(*spec, CallbackFamily::Quadrature, *spec->callback(),
                           1, spec->args);
  if (!spec->prog)
    refuse_callback("the quadrature integrand " + spec->callback_name,
                    spec->prog_why);
  else if (!in_write_array) {
    spec->direct_adj = direct_callback_program(*spec, &spec->direct_adj_why);
    spec->direct_adj_enabled =
        spec->direct_adj && !debug_env("STANLI_NO_QUADRATURE_DIRECT");
  }

  Val a = actuals.at(1).value();
  Val b = actuals.at(2).value();
  if (!is_scalar(a) || !is_scalar(b))
    fail(e.name + ": integration bounds must be scalar", e.raw);
  const uint8_t variant =
      SolverActivity{
          static_cast<uint8_t>(
              (a.autodiff ? 0x1u : 0u) | (b.autodiff ? 0x2u : 0u) |
              (!in_write_array && spec->parameter_count != 0 ? 0x4u : 0u))}
          .byte();
  SlotInfo si = view_of(e.unsized);
  const bool any_active = SolverActivity::of(variant).any();
  si.param_free = !any_active;
  Val result = emit_raw(OP_QUADRATURE, {a.slot, b.slot, theta.slot}, 1, si, {},
                        -1, any_active);
  g.ops.back().variant = variant;
  g.ops.back().udata = spec.get();
  g.udata_pool.push_back(std::move(spec));
  return result;
}
Lowering::Val Lowering::lower_algebra_fn(const mir::Expr& e,
                                         CallArguments& actuals) {
  if (in_write_array && e.args.size() == 8)
    for (size_t k = 5; k < 8; ++k)
      if (needs_runtime_value(e.args[k])) return lower_program_expression(e);
  if (actuals.size() != 5 && actuals.size() != 8)
    fail(e.name + ": expected 5 or 8 arguments", e.raw);
  if (e.unsized.leaf != mir::UnsizedLeaf::Vector || e.unsized.depth != 0)
    fail("algebra_solver: result must be a vector", e.raw);

  // Argument zero is a callback name, not a value acquisition. It must stay
  // source-level so the callback can be retained in AlgebraSpec.
  const mir::Expr& system_expr = actuals.at(0).expr();
  const std::vector<mir::UnsizedView> views{{0, mir::UnsizedLeaf::Vector},
                                            {0, mir::UnsizedLeaf::Vector},
                                            {1, mir::UnsizedLeaf::Real},
                                            {1, mir::UnsizedLeaf::Int}};
  const mir::FunDef* resolved = mir::find_function(fun_defs, system_expr);
  if (resolved == nullptr)
    fail("algebra_solver: unknown algebraic system " + system_expr.name, e.raw);
  const mir::FunDef& f = *resolved;
  if (f.arg_views.size() != 4 || f.arg_names.size() != 4 ||
      f.arg_views[0].depth != 0 ||
      f.arg_views[0].leaf != mir::UnsizedLeaf::Vector ||
      f.arg_views[1].depth != 0 ||
      f.arg_views[1].leaf != mir::UnsizedLeaf::Vector ||
      f.arg_views[2].depth != 1 ||
      f.arg_views[2].leaf != mir::UnsizedLeaf::Real ||
      f.arg_views[3].depth != 1 || f.arg_views[3].leaf != mir::UnsizedLeaf::Int)
    fail(
        "algebra_solver: system must take (vector, vector, array[] real, "
        "array[] int)",
        e.raw);

  auto spec = std::make_shared<AlgebraSpec>();
  spec->adopt(fun_defs);
  spec->system_name = mir::function_key(f);
  spec->select(*mir::algebra_call(e.name));
  spec->x_r = actuals.at(3).require_constant_reals("algebra_solver x_r");
  spec->x_i = actuals.at(4).require_constant_ints("algebra_solver x_i");
  if (actuals.size() == 8) {
    spec->relative_tolerance =
        actuals.at(5)
            .require_constant_reals("algebra_solver relative tolerance")
            .at(0);
    spec->function_tolerance =
        actuals.at(6)
            .require_constant_reals("algebra_solver function tolerance")
            .at(0);
    spec->max_num_steps =
        actuals.at(7).require_constant_int("algebra_solver maximum steps");
  }

  Val x = actuals.at(1).value();
  Val y = actuals.at(2).value();
  if (!is_vector(x.si) || !is_vector(y.si))
    fail("algebra_solver: initial guess and parameters must be vectors", e.raw);
  const int64_t n = g.slots[x.slot].len;
  if (n > std::numeric_limits<int>::max() ||
      g.slots[y.slot].len > std::numeric_limits<int>::max() ||
      spec->x_r.size() > (size_t)std::numeric_limits<int>::max())
    fail(
        "algebra_solver: argument is too large for the callback register "
        "program",
        e.raw);

  std::vector<RhsArg> args(3);
  args[0].is_param = true;
  args[0].len = (int)g.slots[y.slot].len;
  args[1].len = (int)spec->x_r.size();
  args[2].is_int = true;
  args[2].ints = spec->x_i;
  compile_callback_program(*spec, CallbackFamily::Algebra, *spec->system(),
                           (int)n, args);
  if (!spec->prog)
    refuse_callback("the algebraic system " + spec->system_name,
                    spec->prog_why);

  SlotInfo si = view_of(e.unsized);
  si.param_free = x.si.param_free && y.si.param_free;
  Val result =
      emit_raw(OP_ALGEBRA_SOLVER, {x.slot, y.slot}, n, si, {}, -1, y.autodiff);
  g.ops.back().variant = y.autodiff ? 0x1u : 0x0u;
  g.ops.back().udata = spec.get();
  g.udata_pool.push_back(std::move(spec));
  return result;
}
// The op tail both ODE families share: report an interpreter fallback,
// emit OP_ODE and hand the spec to the graph.
Lowering::Val Lowering::emit_ode(std::shared_ptr<OdeSpec> spec, const Val& z0,
                                 const Val& theta, int64_t N, int64_t S,
                                 SlotInfo result_si, std::optional<Val> t0,
                                 std::optional<Val> ts) {
  if (!spec->prog)
    refuse_callback("the ODE right-hand side " + spec->rhs_name,
                    spec->prog_why);
  if (spec->prog &&
      (spec->solver == OdeSpec::RK45 || spec->solver == OdeSpec::CKRK ||
       spec->solver == OdeSpec::BDF || spec->solver == OdeSpec::ADAMS)) {
    spec->direct_rk = direct_callback_program(*spec, &spec->direct_rk_why);
    spec->direct_rk_enabled =
        spec->direct_rk && !debug_env("STANLI_NO_ODE_DIRECT_RK");
  }
  Val v = t0 && ts ? emit_value(OP_ODE, {z0, theta, *t0, *ts}, N * S, result_si,
                                {(int)N, (int)S})
                   : emit_value(OP_ODE, {z0, theta}, N * S, result_si,
                                {(int)N, (int)S});
  g.ops.back().variant =
      SolverActivity{(uint8_t)((z0.autodiff ? 0x1u : 0u) |
                               (theta.autodiff ? 0x2u : 0u) |
                               (t0 && t0->autodiff ? 0x4u : 0u) |
                               (ts && ts->autodiff ? 0x8u : 0u))}
          .byte();
  g.ops.back().udata = spec.get();
  g.udata_pool.push_back(std::move(spec));
  return v;
}
SlotInfo Lowering::ode_result_view(const mir::Expr& e, int64_t N, int64_t S) {
  if (e.unsized.depth == 1 && e.unsized.leaf == mir::UnsizedLeaf::Vector)
    return array_view({N, S}, ViewKind::Vector);
  if (e.unsized.depth == 2 && (e.unsized.leaf == mir::UnsizedLeaf::Real ||
                               e.unsized.leaf == mir::UnsizedLeaf::Int))
    return array_view({N, S}, ViewKind::Flat);
  fail("ODE result has unsupported logical type", e.raw);
}
// The modern variadic family: ode_rk45 / ode_bdf / ode_adams / ode_ckrk
// and their _tol forms.
//
//   ode_SOLVER(f, y0, t0, ts, ...args)
//   ode_SOLVER_tol(f, y0, t0, ts, rtol, atol, max_steps, ...args)
//
// Everything after the fixed prefix is passed straight through to the
// right-hand side, in any number and any type. They reduce to the same
// calling convention integrate_ode_* has always used -- autodiff reals
// packed in order, data reals packed in order, integers as compile-time
// constants -- so the kernel and the register machine are unchanged;
// only the packing at this end is new.
std::optional<Lowering::Val> Lowering::lower_ode_variadic(
    const mir::Expr& e, CallArguments& actuals) {
  const auto call = mir::ode_call(e.name);
  if (!call || call->legacy || call->method == mir::OdeMethod::Adjoint)
    return std::nullopt;
  const size_t fixed = call->callback_args_begin;
  if (actuals.size() < fixed) fail(e.name + ": unexpected arity", e.raw);
  auto spec = std::make_shared<OdeSpec>();
  // Argument zero is the callback name retained in OdeSpec, not a lowered
  // value. The remaining fixed arguments are acquired in the historical
  // order below because constant probing can be observable through errors.
  const mir::Expr& rhs_expr = actuals.at(0).expr();
  if (mir::find_function(fun_defs, rhs_expr) == nullptr)
    fail(e.name + ": unknown right-hand side " + rhs_expr.name, e.raw);
  spec->adopt(fun_defs);
  spec->rhs_name = mir::function_key(rhs_expr);
  spec->solver = ode_solver(call->method);
  spec->stiff = spec->solver == OdeSpec::BDF || spec->solver == OdeSpec::ADAMS;
  stamp_ode_defaults(*spec);
  const bool runtime_times =
      !e.args[2].data_only || !e.args[3].data_only ||
      (in_write_array &&
       (needs_runtime_value(e.args[2]) || needs_runtime_value(e.args[3])));
  Val t0, ts;
  if (runtime_times) {
    t0 = actuals.at(2).value();
    ts = actuals.at(3).value();
    if (!is_scalar(t0) || !is_array(ts.si))
      fail(e.name + ": initial time or output times has the wrong type", e.raw);
  } else {
    spec->t0 = actuals.at(2).require_constant_reals("ODE initial time").at(0);
    spec->ts = actuals.at(3).require_constant_reals("ODE output times");
  }
  if (call->with_tolerance) {
    spec->rtol =
        actuals.at(4).require_constant_reals("ODE relative tolerance").at(0);
    spec->atol =
        actuals.at(5).require_constant_reals("ODE absolute tolerance").at(0);
    spec->max_steps =
        (long)actuals.at(6).require_constant_reals("ODE maximum steps").at(0);
  }

  // Classify and pack. Data arguments fold into the spec here and never
  // reach the graph; autodiff ones are concatenated in argument order
  // into the single theta input the op takes, which is the order
  // compile_rhs_args assigns their register sub-ranges in.
  std::vector<RhsArg> rargs;
  std::vector<Val> param_parts;
  for (size_t k = fixed; k < actuals.size(); ++k) {
    LoweredArgument& actual = actuals.at(k);
    const mir::Expr& a = actual.expr();
    RhsArg ra;
    const bool is_int = a.unsized.leaf == mir::UnsizedLeaf::Int;
    if (is_int && a.data_only && !(in_write_array && needs_runtime_value(a))) {
      ra.is_int = true;
      ra.ints = actual.require_constant_ints("ODE integer argument");
      if (a.unsized.depth) {
        const auto* entry = actual.pure_value();
        ra.dims = entry && !entry->dims.empty()
                      ? entry->dims
                      : logical_shape(actual.value(), "callback integer array");
      }
    } else if (a.data_only && !in_write_array) {
      // One evaluation, held in a local. Calling const_values(a) twice
      // and taking begin() from one temporary and end() from the other
      // is an invalid range, and it does not fail loudly: it appended
      // hundreds of garbage doubles to x_r and surfaced much later as
      // "ode parameters and data[927] is nan".
      const std::vector<double>& vals =
          actual.require_constant_reals("ODE data argument");
      ra.len = (int)vals.size();
      if (a.unsized.depth == 0 && a.unsized.leaf == mir::UnsizedLeaf::Matrix) {
        const auto* entry = actual.pure_value();
        const auto dims =
            entry && entry->dims.size() == 2
                ? entry->dims
                : logical_shape(actual.value(), "matrix callback argument");
        ra.rows = dims.at(0);
        ra.cols = dims.at(1);
      }
      if (a.unsized.depth) {
        const auto* entry = actual.pure_value();
        ra.dims = entry && !entry->dims.empty()
                      ? entry->dims
                      : logical_shape(actual.value(), "callback array");
        const auto packed =
            graph_container_order(vals, ra.dims, a.unsized.depth);
        spec->x_r.insert(spec->x_r.end(), packed.begin(), packed.end());
      } else {
        spec->x_r.insert(spec->x_r.end(), vals.begin(), vals.end());
      }
    } else {
      if (is_int && !in_write_array)
        fail(e.name + ": integer argument " + std::to_string(k - fixed + 1) +
                 " is not data",
             e.raw);
      const Val v = actual.value();
      ra.is_int = is_int;
      ra.is_param = true;
      ra.len = (int)g.slots[v.slot].len;
      if (a.unsized.depth) ra.dims = logical_shape(v, "callback array");
      if (v.si.kind == ViewKind::Matrix) {
        ra.rows = v.si.rows;
        ra.cols = v.si.cols;
      }
      param_parts.push_back(v);
    }
    rargs.push_back(std::move(ra));
  }

  Val z0 = actuals.at(1).value();
  const int64_t S = g.slots[z0.slot].len;
  const int64_t N =
      runtime_times ? g.slots[ts.slot].len : (int64_t)spec->ts.size();
  if (runtime_times) spec->ts.resize((size_t)N);

  // One contiguous theta. A model with a single parameter argument --
  // which is most of them -- gets its slot used directly and pays for
  // no copy at all; more than one chains through CONCAT2, whose
  // backward already splits the adjoint back out.
  Val theta;
  if (param_parts.empty()) {
    theta = constant(0.0);
    // len 1, unread: n_th is 0
  } else {
    theta = param_parts[0];
    int64_t acc = g.slots[theta.slot].len;
    for (size_t k = 1; k < param_parts.size(); ++k) {
      const int64_t add = g.slots[param_parts[k].slot].len;
      theta = emit_value(OP_CONCAT2, {theta, param_parts[k]}, acc + add);
      acc += add;
    }
  }

  spec->args = rargs;
  compile_callback_program(*spec, CallbackFamily::Ode, *spec->rhs(), (int)S,
                           rargs);
  if (!spec->prog)
    refuse_callback("the ODE right-hand side " + spec->rhs_name,
                    spec->prog_why);
  if (runtime_times)
    return emit_ode(std::move(spec), z0, theta, N, S, ode_result_view(e, N, S),
                    t0, ts);
  return emit_ode(std::move(spec), z0, theta, N, S, ode_result_view(e, N, S));
}
// The integrate_ode_* family.
std::optional<Lowering::Val> Lowering::lower_ode_fn(const mir::Expr& e,
                                                    CallArguments& actuals) {
  if (in_write_array) {
    const auto call = mir::ode_call(e.name);
    if (call && call->method != mir::OdeMethod::Adjoint &&
        (call->legacy ? e.args.size() == 10 : call->with_tolerance)) {
      const size_t begin = call->legacy ? 7 : 4;
      for (size_t k = begin; k < begin + 3; ++k)
        if (needs_runtime_value(e.args[k])) return lower_program_expression(e);
    }
  }
  if (auto v = lower_ode_variadic(e, actuals)) return v;
  const auto call = mir::ode_call(e.name);
  if (call && call->legacy) {
    const OdeSpec::Solver legacy_solver =
        call->method == mir::OdeMethod::Rk45  ? OdeSpec::RK45
        : call->method == mir::OdeMethod::Bdf ? OdeSpec::BDF
                                              : OdeSpec::ADAMS;
    // integrate_ode_*(f, z_init, t0, ts, theta, x_r, x_i[, rtol, atol,
    // max_steps]). Everything but z_init and theta is data, and is
    // captured in the spec the kernel reads through the op payload.
    if (actuals.size() < 7) fail(e.name + ": unexpected arity", e.raw);
    auto spec = std::make_shared<OdeSpec>();
    // The callback name is retained as source metadata; all value-bearing
    // actuals use the lazy wrapper so each is acquired once.
    const mir::Expr& rhs_expr = actuals.at(0).expr();
    auto fit = fun_defs.find(mir::function_key(rhs_expr));
    if (fit == fun_defs.end())
      fail(e.name + ": unknown right-hand side " + rhs_expr.name, e.raw);
    spec->adopt(fun_defs);
    spec->rhs_name = mir::function_key(rhs_expr);
    spec->legacy = true;
    spec->solver = legacy_solver;
    spec->stiff =
        spec->solver == OdeSpec::BDF || spec->solver == OdeSpec::ADAMS;
    stamp_ode_defaults(*spec);
    spec->t0 = actuals.at(2).require_constant_reals("ODE initial time").at(0);
    spec->ts = actuals.at(3).require_constant_reals("ODE output times");
    spec->x_r = actuals.at(5).require_constant_reals("ODE real data");
    spec->x_i = actuals.at(6).require_constant_ints("ODE integer data");
    if (actuals.size() >= 10) {
      spec->rtol =
          actuals.at(7).require_constant_reals("ODE relative tolerance").at(0);
      spec->atol =
          actuals.at(8).require_constant_reals("ODE absolute tolerance").at(0);
      spec->max_steps =
          (long)actuals.at(9).require_constant_reals("ODE maximum steps").at(0);
    }
    Val z0 = actuals.at(1).value();
    Val theta = actuals.at(4).value();
    const int64_t S = g.slots[z0.slot].len;
    const int64_t N = (int64_t)spec->ts.size();
    // Compile the right-hand side now that its argument sizes are known.
    // A failure here is not a compile error: the interpreter still runs it.
    spec->args.resize(3);
    spec->args[0].is_param = true;
    spec->args[0].len = (int)g.slots[theta.slot].len;
    spec->args[1].len = (int)spec->x_r.size();
    spec->args[2].is_int = true;
    spec->args[2].ints = spec->x_i;
    compile_callback_program(*spec, CallbackFamily::Ode, *spec->rhs(), (int)S,
                             spec->args);
    return emit_ode(std::move(spec), z0, theta, N, S, ode_result_view(e, N, S));
  }
  return std::nullopt;
}

// ---------------------------------------------------------------------------
// Higher-order calls inside a StanLIR region
//
// A solver call inside a necessity island stays the graph kernel that the
// same call becomes outside one: the region emits a CallKernel that owns
// the same specification object a graph op would own, and the kernel's
// binder sizes its scratch and wires its reverse mode.

namespace {
bool region_scalar(const ir::RegionValue& v) {
  return v.view.kind == ViewKind::Flat;
}

ir::RegionValue region_vector(ir::ValueId v, int64_t len) {
  ir::RegionValue r;
  r.v = v;
  r.view.kind = ViewKind::Vector;
  r.view.len = len;
  return r;
}

// Solver controls [begin, begin + count) packed into one vector.
ir::RegionValue region_solver_controls(ir::RegionCalls& c, const mir::Expr& e,
                                       size_t begin, size_t count = 3) {
  std::vector<ir::ValueId> parts;
  for (size_t k = 0; k < count; ++k) {
    const ir::RegionValue value = c.value(e.args[begin + k]);
    if (!region_scalar(value))
      c.refuse(e.name + ": solver control must be scalar");
    ir::ValueId x = c.materialize(value);
    if (value.view.is_int) x = c.builder().cast(ir::CastOp::ToF64, x);
    parts.push_back(x);
  }
  return region_vector(c.builder().concat(parts), (int64_t)count);
}
}  // namespace

ir::RegionValue Lowering::region_callback_theta(ir::RegionCalls& c,
                                                const mir::Expr& e,
                                                size_t begin, size_t end,
                                                RetainedCallback& spec,
                                                int* parameter_count) {
  std::vector<ir::RegionValue> active =
      pack_callback_arguments<ir::RegionValue>(
          spec, e.args, begin, end,
          [&](size_t i, RhsArg& binding) {
            ir::RegionValue value = c.value(e.args[i]);
            if (e.args[i].unsized.depth) binding.dims = value.view.dims;
            if (value.view.kind == ViewKind::Matrix) {
              binding.rows = value.view.rows;
              binding.cols = value.view.cols;
            }
            const int64_t len = value.view.len;
            return std::make_pair(std::move(value), len);
          },
          [&](size_t i, RhsArg& binding) {
            auto evaluated = region_eval(c, e.args[i]);
            if (!evaluated)
              c.refuse(e.name +
                       " data argument must be data-only and known at compile "
                       "time");
            const DataMap::Entry& value = *evaluated;
            if (value.is_int)
              c.refuse(e.name + ": real data argument is integer-valued");
            if (e.args[i].unsized.depth) binding.dims = value.dims;
            const bool matrix =
                e.args[i].unsized.depth == 0 &&
                e.args[i].unsized.leaf == mir::UnsizedLeaf::Matrix;
            if (matrix) {
              if (value.dims.size() != 2)
                c.refuse(e.name +
                         ": matrix callback argument has incomplete logical "
                         "dimensions");
              binding.rows = value.dims[0];
              binding.cols = value.dims[1];
            }
            const bool nested_matrix =
                e.args[i].unsized.depth != 0 &&
                e.args[i].unsized.leaf == mir::UnsizedLeaf::Matrix;
            return graph_order(value, matrix, nested_matrix);
          },
          [&](size_t i, RhsArg& binding) -> std::optional<std::vector<int>> {
            const ir::RegionValue value = c.value(e.args[i]);
            if (!value.known || !value.view.is_int) return std::nullopt;
            std::vector<int> ints(value.kv.begin(), value.kv.end());
            if (e.args[i].unsized.depth == 0) return ints;
            binding.dims = value.view.dims.empty()
                               ? std::vector<int64_t>{value.view.len}
                               : value.view.dims;
            // Integer constants keep Stan's serialized order (rhs_arg.hpp).
            if (binding.dims.size() > 1)
              ints = serialized_container_order(ints, binding.dims,
                                                binding.dims.size());
            return ints;
          },
          [&](const std::string& message) {
            c.refuse(e.name + ": " + message);
          },
          in_write_array);
  int64_t total = 0;
  std::vector<ir::ValueId> parts;
  for (const ir::RegionValue& value : active) {
    if (value.view.len > std::numeric_limits<int>::max() - total)
      c.refuse(e.name + ": active callback arguments are too large");
    total += value.view.len;
    if (value.view.len == 0) continue;
    ir::ValueId x = c.materialize(value);
    if (value.view.is_int) x = c.builder().cast(ir::CastOp::ToF64, x);
    parts.push_back(x);
  }
  *parameter_count = (int)total;
  if (total == 0) {
    ir::RegionValue zero;
    zero.known = true;
    zero.kv = {0.0};
    zero.view.kind = ViewKind::Vector;
    zero.view.len = 1;
    return zero;
  }
  return region_vector(parts.size() == 1 ? parts[0] : c.builder().concat(parts),
                       total);
}

bool Lowering::region_variadic_algebra(const mir::Expr& e, ir::RegionCalls& c,
                                       ir::RegionValue* out) {
  const auto call = mir::algebra_call(e.name);
  if (!call || call->legacy) return false;
  if (e.args.size() < call->callback_args_begin ||
      e.args[0].kind != mir::Expr::Var)
    c.refuse(e.name + ": expected a callback and an initial guess");
  if (e.unsized.depth != 0 || e.unsized.leaf != mir::UnsizedLeaf::Vector)
    c.refuse(e.name + ": result must be a vector");
  const mir::FunDef* system = mir::find_function(fun_defs, e.args[0]);
  if (system == nullptr)
    c.refuse(e.name + ": unknown algebraic system " + e.args[0].name);

  auto spec = std::make_shared<AlgebraSpec>();
  spec->adopt(fun_defs);
  spec->system_name = mir::function_key(*system);
  spec->select(*call);
  ir::RegionValue controls;
  const bool runtime_controls = in_write_array && call->with_tolerance;
  if (runtime_controls) {
    controls = region_solver_controls(c, e, 2);
  } else if (call->with_tolerance) {
    spec->relative_tolerance =
        region_scalar_real(c, e.args[2], e.name + " relative tolerance");
    spec->function_tolerance =
        region_scalar_real(c, e.args[3], e.name + " function tolerance");
    spec->max_num_steps =
        region_scalar_int(c, e.args[4], e.name + " maximum steps");
  }

  int parameter_count = 0;
  const ir::RegionValue theta = region_callback_theta(
      c, e, call->callback_args_begin, e.args.size(), *spec, &parameter_count);
  const ir::RegionValue x = c.value(e.args[1]);
  if (x.view.kind != ViewKind::Vector)
    c.refuse(e.name + ": initial guess must be a vector");
  compile_callback_program(*spec, CallbackFamily::Algebra, *spec->system(),
                           (int)x.view.len, spec->args);
  if (!spec->prog)
    refuse_callback("the algebraic system " + spec->system_name,
                    spec->prog_why);

  ir::OuterValue result;
  result.kind = ViewKind::Vector;
  result.len = x.view.len;
  std::vector<ir::RegionValue> inputs{x, theta};
  if (runtime_controls) inputs.push_back(controls);
  *out = c.kernel(OP_ALGEBRA_SOLVER, inputs, result,
                  in_write_array || parameter_count == 0 ? 0u : 0x1u,
                  in_write_array ? 0u : 0x2u, {}, spec, e.name);
  return true;
}

bool Lowering::region_quadrature(const mir::Expr& e, ir::RegionCalls& c,
                                 ir::RegionValue* out) {
  const auto call = mir::quadrature_call(e.name);
  if (!call) return false;
  if (e.unsized.depth != 0 || e.unsized.leaf != mir::UnsizedLeaf::Real)
    c.refuse(e.name + ": result must be a real");

  size_t callback_end = e.args.size();
  if (call->legacy) {
    if (e.args.size() != 6 && e.args.size() != 7)
      c.refuse(e.name + ": expected 6 or 7 arguments");
    callback_end = 6;
  } else if (call->with_tolerance) {
    if (e.args.size() < 6)
      c.refuse(e.name + ": expected controls followed by callback arguments");
  } else if (e.args.size() < 3) {
    c.refuse(e.name + ": expected callback and integration bounds");
  }
  if (e.args[0].kind != mir::Expr::Var)
    c.refuse(e.name + ": integrand is not a function name");
  const mir::FunDef* integrand = mir::find_function(fun_defs, e.args[0]);
  if (!integrand) c.refuse(e.name + ": unknown integrand " + e.args[0].name);

  auto spec = std::make_shared<QuadratureSpec>();
  spec->adopt(fun_defs);
  spec->callback_name = mir::function_key(*integrand);
  spec->method = call->method;
  ir::RegionValue controls;
  const bool runtime_controls =
      in_write_array &&
      (call->legacy ? e.args.size() == 7 : call->with_tolerance);
  if (runtime_controls) {
    controls = region_solver_controls(c, e, call->legacy ? 6 : 3,
                                      call->legacy ? 1 : 3);
  } else if (call->legacy && e.args.size() == 7) {
    spec->relative_tolerance =
        region_scalar_real(c, e.args[6], "quadrature tolerance");
  } else if (call->with_tolerance) {
    spec->relative_tolerance =
        region_scalar_real(c, e.args[3], "quadrature relative tolerance");
    spec->absolute_tolerance =
        region_scalar_real(c, e.args[4], "quadrature absolute tolerance");
    spec->max_steps = static_cast<int>(
        region_scalar_int(c, e.args[5], "quadrature maximum steps"));
  }

  const ir::RegionValue theta =
      region_callback_theta(c, e, call->callback_args_begin, callback_end,
                            *spec, &spec->parameter_count);
  compile_callback_program(*spec, CallbackFamily::Quadrature, *spec->callback(),
                           1, spec->args);
  if (!spec->prog) {
    refuse_callback("the quadrature integrand " + spec->callback_name,
                    spec->prog_why);
  } else if (!in_write_array) {
    spec->direct_adj = direct_callback_program(*spec, &spec->direct_adj_why);
    spec->direct_adj_enabled =
        spec->direct_adj && !debug_env("STANLI_NO_QUADRATURE_DIRECT");
  }

  const ir::RegionValue a = c.value(e.args[1]);
  const ir::RegionValue b = c.value(e.args[2]);
  if (!region_scalar(a) || !region_scalar(b))
    c.refuse(e.name + ": integration bounds must be scalar");
  const uint8_t variant =
      in_write_array
          ? 0u
          : static_cast<uint8_t>((!e.args[1].data_only ? 0x1u : 0u) |
                                 (!e.args[2].data_only ? 0x2u : 0u) |
                                 (spec->parameter_count != 0 ? 0x4u : 0u));
  ir::OuterValue result;
  std::vector<ir::RegionValue> inputs{a, b, theta};
  if (runtime_controls) inputs.push_back(controls);
  *out = c.kernel(OP_QUADRATURE, inputs, result, variant, variant, {}, spec,
                  e.name);
  return true;
}

bool Lowering::region_ode(const mir::Expr& e, ir::RegionCalls& c,
                          ir::RegionValue* out) {
  const auto call = mir::ode_call(e.name);
  if (!call || call->method == mir::OdeMethod::Adjoint) return false;
  if (e.args.size() < call->callback_args_begin ||
      e.args[0].kind != mir::Expr::Var)
    c.refuse(e.name + ": expected a right-hand side, state, and times");

  auto spec = std::make_shared<OdeSpec>();
  spec->adopt(fun_defs);
  spec->rhs_name = mir::function_key(e.args[0]);
  if (!spec->rhs())
    c.refuse(e.name + ": unknown right-hand side " + spec->rhs_name);
  spec->solver = ode_solver(call->method);
  spec->legacy = call->legacy;
  spec->stiff = spec->solver == OdeSpec::BDF || spec->solver == OdeSpec::ADAMS;
  stamp_ode_defaults(*spec);
  const ir::RegionValue z0 = c.value(e.args[1]);
  if ((!call->legacy && z0.view.kind != ViewKind::Vector) ||
      (call->legacy && z0.view.kind != ViewKind::Array))
    c.refuse(e.name + ": initial state has the wrong logical type");
  const int64_t S = z0.view.len;
  ir::RegionValue t0, ts;
  if (call->legacy) {
    spec->t0 = region_scalar_real(c, e.args[2], "ODE initial time");
    spec->ts = region_vector_real(c, e.args[3], "ODE output times");
  } else {
    t0 = c.value(e.args[2]);
    ts = c.value(e.args[3]);
    if (!region_scalar(t0)) c.refuse("ODE initial time must be scalar");
    if (ts.view.kind != ViewKind::Array)
      c.refuse("ODE output times must be an array");
    spec->ts.resize((size_t)ts.view.len);
  }
  const int64_t N = call->legacy ? (int64_t)spec->ts.size() : ts.view.len;
  if (S < 0 || N < 0 || (N && S > std::numeric_limits<int32_t>::max() / N))
    c.refuse(e.name + ": result is too large");
  if (S == 0 || N == 0) {
    // Stan Math's check_nonzero_size, which the solver runs before it
    // integrates, naming the function that the model called. The result
    // has no values, so no kernel runs to raise it.
    MessageSpec reject;
    reject.chunks = {e.name + ": " + (S == 0 ? "initial state" : "times") +
                     " has size 0, but must have a non-zero size"};
    reject.error = MessageError::InvalidArgument;
    c.builder().message(ir::OpKind::Reject, reject, {});
    out->view.kind = ViewKind::Array;
    out->view.len = 0;
    out->view.dims = {N, S};
    out->view.leaf = call->legacy ? ViewKind::Flat : ViewKind::Vector;
    out->known = true;
    out->kv.clear();
    return true;
  }

  ir::RegionValue theta, controls;
  const bool runtime_controls =
      in_write_array &&
      (call->legacy ? e.args.size() == 10 : call->with_tolerance);
  bool theta_active = false;
  if (call->legacy) {
    if (e.args.size() != 7 && e.args.size() != 10)
      c.refuse(e.name + ": expected 7 or 10 arguments");
    theta = c.value(e.args[4]);
    if (theta.view.kind != ViewKind::Array)
      c.refuse(e.name + ": parameters are not an array");
    theta_active = !e.args[4].data_only;
    spec->x_r = region_vector_real(c, e.args[5], "ODE real data");
    auto xi = region_eval(c, e.args[6]);
    if (!xi) c.refuse("ODE integer data must be data-only and known");
    if (!xi->is_int) c.refuse(e.name + ": integer data is real-valued");
    spec->x_i.assign(xi->i.begin(), xi->i.end());
    if (runtime_controls) {
      controls = region_solver_controls(c, e, 7);
    } else if (e.args.size() == 10) {
      spec->rtol = region_scalar_real(c, e.args[7], "ODE relative tolerance");
      spec->atol = region_scalar_real(c, e.args[8], "ODE absolute tolerance");
      spec->max_steps = static_cast<long>(
          region_scalar_real(c, e.args[9], "ODE maximum steps"));
    }
    spec->args.resize(3);
    spec->args[0].is_param = true;
    spec->args[0].len = (int)theta.view.len;
    spec->args[1].len = (int)spec->x_r.size();
    spec->args[2].is_int = true;
    spec->args[2].ints = spec->x_i;
  } else {
    if (runtime_controls) {
      controls = region_solver_controls(c, e, 4);
    } else if (call->with_tolerance) {
      spec->rtol = region_scalar_real(c, e.args[4], "ODE relative tolerance");
      spec->atol = region_scalar_real(c, e.args[5], "ODE absolute tolerance");
      spec->max_steps = region_scalar_int(c, e.args[6], "ODE maximum steps");
    }
    int parameter_count = 0;
    theta = region_callback_theta(c, e, call->callback_args_begin,
                                  e.args.size(), *spec, &parameter_count);
    theta_active = parameter_count != 0;
  }
  compile_callback_program(*spec, CallbackFamily::Ode, *spec->rhs(), (int)S,
                           spec->args);
  if (!spec->prog)
    refuse_callback("the ODE right-hand side " + spec->rhs_name,
                    spec->prog_why);
  // The generated derivative program, as emit_ode attaches it.
  if (spec->solver == OdeSpec::RK45 || spec->solver == OdeSpec::CKRK ||
      spec->solver == OdeSpec::BDF || spec->solver == OdeSpec::ADAMS) {
    spec->direct_rk = direct_callback_program(*spec, &spec->direct_rk_why);
    spec->direct_rk_enabled =
        spec->direct_rk && !debug_env("STANLI_NO_ODE_DIRECT_RK");
  }

  ir::OuterValue result;
  result.kind = ViewKind::Array;
  result.len = N * S;
  result.dims = {N, S};
  result.leaf = call->legacy ? ViewKind::Flat : ViewKind::Vector;
  const uint8_t activity =
      in_write_array
          ? 0u
          : static_cast<uint8_t>(
                (e.args[1].data_only ? 0u : 0x1u) | (theta_active ? 0x2u : 0u) |
                (!call->legacy && !e.args[2].data_only ? 0x4u : 0u) |
                (!call->legacy && !e.args[3].data_only ? 0x8u : 0u));
  std::vector<ir::RegionValue> inputs{z0, theta};
  if (!call->legacy) {
    inputs.push_back(t0);
    inputs.push_back(ts);
  }
  if (runtime_controls) inputs.push_back(controls);
  *out = c.kernel(OP_ODE, inputs, result, SolverActivity{activity}.byte(),
                  activity, {(int32_t)N, (int32_t)S}, spec, e.name);
  return true;
}

bool Lowering::region_ode_adjoint(const mir::Expr& e, ir::RegionCalls& c,
                                  ir::RegionValue* out) {
  const auto call = mir::ode_call(e.name);
  if (!call || call->method != mir::OdeMethod::Adjoint) return false;
  if (e.args.size() < call->callback_args_begin ||
      e.args[0].kind != mir::Expr::Var)
    c.refuse(e.name + ": expected a right-hand side and solver controls");

  auto spec = std::make_shared<OdeAdjointSpec>();
  spec->adopt(fun_defs);
  spec->rhs_name = mir::function_key(e.args[0]);
  spec->callback_name = spec->rhs_name;
  if (!spec->rhs())
    c.refuse(e.name + ": unknown right-hand side " + spec->rhs_name);
  const auto real = [&](size_t i, const char* role) {
    return region_scalar_real(c, e.args[i], std::string("adjoint ODE ") + role);
  };
  const auto reals = [&](size_t i, const char* role) {
    return region_vector_real(c, e.args[i], std::string("adjoint ODE ") + role);
  };
  const auto integer = [&](size_t i, const char* role) {
    return region_scalar_int(c, e.args[i], std::string("adjoint ODE ") + role);
  };
  if (!in_write_array) {
    spec->relative_tolerance_forward = real(4, "forward relative tolerance");
    spec->absolute_tolerance_forward = reals(5, "forward absolute tolerance");
    spec->relative_tolerance_backward = real(6, "backward relative tolerance");
    spec->absolute_tolerance_backward = reals(7, "backward absolute tolerance");
    spec->relative_tolerance_quadrature =
        real(8, "quadrature relative tolerance");
    spec->absolute_tolerance_quadrature =
        real(9, "quadrature absolute tolerance");
    spec->max_num_steps = integer(10, "maximum steps");
    spec->num_steps_between_checkpoints = integer(11, "checkpoint interval");
    spec->interpolation_polynomial =
        (int)integer(12, "interpolation polynomial");
    spec->solver_forward = (int)integer(13, "forward solver");
    spec->solver_backward = (int)integer(14, "backward solver");
  }

  const ir::RegionValue y0 = c.value(e.args[1]);
  const ir::RegionValue t0 = c.value(e.args[2]);
  const ir::RegionValue ts = c.value(e.args[3]);
  if (y0.view.kind != ViewKind::Vector)
    c.refuse(e.name + ": initial state must be a vector");
  if (!region_scalar(t0)) c.refuse(e.name + ": initial time must be scalar");
  if (ts.view.kind != ViewKind::Array)
    c.refuse(e.name + ": output times must be an array");
  const int64_t S = y0.view.len;
  const int64_t N = ts.view.len;
  if (!in_write_array &&
      ((int64_t)spec->absolute_tolerance_forward.size() != S ||
       (int64_t)spec->absolute_tolerance_backward.size() != S))
    c.refuse(e.name + ": absolute tolerance vectors must match state size");
  if (S < 0 || N < 0 || (N && S > std::numeric_limits<int32_t>::max() / N))
    c.refuse(e.name + ": result is too large");

  ir::RegionValue controls;
  if (in_write_array) {
    std::vector<ir::ValueId> parts;
    for (size_t k = 4; k < 15; ++k) {
      const ir::RegionValue value = c.value(e.args[k]);
      const bool vector = k == 5 || k == 7;
      if (vector ? value.view.kind != ViewKind::Vector || value.view.len != S
                 : !region_scalar(value))
        c.refuse("adjoint ODE control shape mismatch");
      if (value.view.len == 0) continue;
      ir::ValueId x = c.materialize(value);
      if (value.view.is_int) x = c.builder().cast(ir::CastOp::ToF64, x);
      parts.push_back(x);
    }
    controls = region_vector(c.builder().concat(parts), 2 * S + 9);
  }

  int parameter_count = 0;
  const ir::RegionValue theta = region_callback_theta(
      c, e, call->callback_args_begin, e.args.size(), *spec, &parameter_count);
  compile_callback_program(*spec, CallbackFamily::Ode, *spec->rhs(), (int)S,
                           spec->args);
  if (!spec->prog)
    refuse_callback("the adjoint ODE right-hand side " + spec->rhs_name,
                    spec->prog_why);

  ir::OuterValue result;
  result.kind = ViewKind::Array;
  result.len = N * S;
  result.dims = {N, S};
  result.leaf = ViewKind::Vector;
  const uint8_t activity =
      in_write_array ? 0u
                     : static_cast<uint8_t>((!e.args[1].data_only ? 0x1u : 0u) |
                                            (!e.args[2].data_only ? 0x2u : 0u) |
                                            (!e.args[3].data_only ? 0x4u : 0u) |
                                            (parameter_count != 0 ? 0x8u : 0u));
  std::vector<ir::RegionValue> inputs{y0, t0, ts, theta};
  if (in_write_array) inputs.push_back(controls);
  *out =
      c.kernel(OP_ODE_ADJOINT, inputs, result, SolverActivity{activity}.byte(),
               activity, {(int32_t)N, (int32_t)S}, spec, e.name);
  return true;
}

bool Lowering::region_dae(const mir::Expr& e, ir::RegionCalls& c,
                          ir::RegionValue* out) {
  const auto call = mir::dae_call(e.name);
  if (!call) return false;
  if (e.args.size() < call->callback_args_begin ||
      e.args[0].kind != mir::Expr::Var)
    c.refuse(e.name + ": expected a residual, initial conditions, and times");

  auto spec = std::make_shared<DaeSpec>();
  spec->adopt(fun_defs);
  spec->residual_name = mir::function_key(e.args[0]);
  spec->callback_name = spec->residual_name;
  if (!spec->residual())
    c.refuse(e.name + ": unknown residual " + spec->residual_name);
  spec->t0 = region_scalar_real(c, e.args[3], "DAE initial time");
  spec->ts = region_vector_real(c, e.args[4], "DAE output times");
  ir::RegionValue controls;
  const bool runtime_controls = in_write_array && call->with_tolerance;
  if (runtime_controls) {
    controls = region_solver_controls(c, e, 5);
  } else if (call->with_tolerance) {
    spec->rtol = region_scalar_real(c, e.args[5], "DAE relative tolerance");
    spec->atol = region_scalar_real(c, e.args[6], "DAE absolute tolerance");
    spec->max_steps = region_scalar_int(c, e.args[7], "DAE maximum steps");
  }

  const ir::RegionValue y0 = c.value(e.args[1]);
  const ir::RegionValue yp0 = c.value(e.args[2]);
  if (y0.view.kind != ViewKind::Vector || yp0.view.kind != ViewKind::Vector)
    c.refuse(e.name + ": initial state and derivative must be vectors");
  if (y0.view.len != yp0.view.len)
    c.refuse(e.name + ": initial state and derivative sizes differ");
  const int64_t S = y0.view.len;
  const int64_t N = (int64_t)spec->ts.size();
  if (S < 0 || N < 0 || (N && S > std::numeric_limits<int32_t>::max() / N))
    c.refuse(e.name + ": result is too large");

  int parameter_count = 0;
  const ir::RegionValue theta = region_callback_theta(
      c, e, call->callback_args_begin, e.args.size(), *spec, &parameter_count);
  compile_callback_program(*spec, CallbackFamily::Dae, *spec->residual(),
                           (int)S, spec->args);
  if (!spec->prog)
    refuse_callback("the DAE residual " + spec->residual_name, spec->prog_why);

  ir::OuterValue result;
  result.kind = ViewKind::Array;
  result.len = N * S;
  result.dims = {N, S};
  result.leaf = ViewKind::Vector;
  const uint8_t activity =
      in_write_array ? 0u
                     : static_cast<uint8_t>((!e.args[1].data_only ? 0x1u : 0u) |
                                            (!e.args[2].data_only ? 0x2u : 0u) |
                                            (parameter_count != 0 ? 0x4u : 0u));
  std::vector<ir::RegionValue> inputs{y0, yp0, theta};
  if (runtime_controls) inputs.push_back(controls);
  *out = c.kernel(OP_DAE, inputs, result, SolverActivity{activity}.byte(),
                  activity, {(int32_t)N, (int32_t)S}, spec, e.name);
  return true;
}

bool Lowering::region_higher_order(const mir::Expr& e, ir::RegionCalls& c,
                                   ir::RegionValue* out) {
  const auto higher_order = mir::higher_order_call(e);
  if (!higher_order) return false;
  if (higher_order->family == mir::HigherOrderFamily::Integrate1D)
    return region_quadrature(e, c, out);
  if (higher_order->family == mir::HigherOrderFamily::Ode)
    return region_ode_adjoint(e, c, out) || region_ode(e, c, out);
  if (higher_order->family == mir::HigherOrderFamily::Dae)
    return region_dae(e, c, out);
  if (higher_order->family != mir::HigherOrderFamily::Algebra) return false;
  if (region_variadic_algebra(e, c, out)) return true;
  if (e.name != "algebra_solver" && e.name != "algebra_solver_newton")
    return false;
  if (e.args.size() != 5 && e.args.size() != 8)
    c.refuse("algebra_solver: expected 5 or 8 arguments");
  if (e.args[0].kind != mir::Expr::Var)
    c.refuse("algebra_solver: system is not a function name");
  if (e.unsized.depth != 0 || e.unsized.leaf != mir::UnsizedLeaf::Vector)
    c.refuse("algebra_solver: result must be a vector");
  const mir::FunDef* system = mir::find_function(fun_defs, e.args[0]);
  if (system == nullptr)
    c.refuse("algebra_solver: unknown algebraic system " + e.args[0].name);
  if (system->arg_names.size() != 4)
    c.refuse("algebra_solver: system argument metadata is incomplete");

  auto spec = std::make_shared<AlgebraSpec>();
  spec->adopt(fun_defs);
  spec->system_name = mir::function_key(*system);
  spec->select(*mir::algebra_call(e.name));
  spec->x_r = region_vector_real(c, e.args[3], "algebra_solver x_r");
  auto xi = region_eval(c, e.args[4]);
  if (!xi || !xi->is_int || xi->i.size() != xi->r.size())
    c.refuse("algebra_solver: malformed integer data argument");
  spec->x_i.assign(xi->i.begin(), xi->i.end());
  ir::RegionValue controls;
  const bool runtime_controls = in_write_array && e.args.size() == 8;
  if (runtime_controls) {
    controls = region_solver_controls(c, e, 5);
  } else if (e.args.size() == 8) {
    spec->relative_tolerance =
        region_scalar_real(c, e.args[5], "algebra_solver relative tolerance");
    spec->function_tolerance =
        region_scalar_real(c, e.args[6], "algebra_solver function tolerance");
    spec->max_num_steps =
        region_scalar_int(c, e.args[7], "algebra_solver maximum steps");
  }

  const ir::RegionValue x = c.value(e.args[1]);
  const ir::RegionValue y = c.value(e.args[2]);
  if (x.view.kind != ViewKind::Vector || y.view.kind != ViewKind::Vector)
    c.refuse("algebra_solver: initial guess and parameters must be vectors");
  if (spec->x_r.size() > (size_t)std::numeric_limits<int>::max())
    c.refuse("algebra_solver: argument is too large");

  std::vector<RhsArg> args(3);
  args[0].is_param = true;
  args[0].len = (int)y.view.len;
  args[1].len = (int)spec->x_r.size();
  args[2].is_int = true;
  args[2].ints = spec->x_i;
  compile_callback_program(*spec, CallbackFamily::Algebra, *spec->system(),
                           (int)x.view.len, args);
  if (!spec->prog)
    refuse_callback("the algebraic system " + spec->system_name,
                    spec->prog_why);

  ir::OuterValue result;
  result.kind = ViewKind::Vector;
  result.len = x.view.len;
  const uint8_t active = in_write_array || e.args[2].data_only ? 0u : 0x1u;
  std::vector<ir::RegionValue> inputs{x, y};
  if (runtime_controls) inputs.push_back(controls);
  *out = c.kernel(OP_ALGEBRA_SOLVER, inputs, result, active,
                  in_write_array ? 0u : 0x2u, {}, spec, e.name);
  return true;
}

std::optional<DataMap::Entry> Lowering::region_eval(ir::RegionCalls& c,
                                                    const mir::Expr& arg) {
  mir::Expr literal;
  if (!c.literal(arg, &literal)) return std::nullopt;
  return try_eval_pure(literal);
}

double Lowering::region_scalar_real(ir::RegionCalls& c, const mir::Expr& arg,
                                    const std::string& role) {
  auto value = region_eval(c, arg);
  if (!value) c.refuse(role + " must be data-only and known at compile time");
  if (value->is_int) {
    if (value->i.size() != 1) c.refuse(role + " must be one real");
    return static_cast<double>(value->i[0]);
  }
  if (value->r.size() != 1) c.refuse(role + " must be one real");
  return value->r[0];
}

long Lowering::region_scalar_int(ir::RegionCalls& c, const mir::Expr& arg,
                                 const std::string& role) {
  auto value = region_eval(c, arg);
  if (!value) c.refuse(role + " must be data-only and known at compile time");
  if (!value->is_int || value->i.size() != 1)
    c.refuse(role + " must be one integer");
  return value->i[0];
}

std::vector<double> Lowering::region_vector_real(ir::RegionCalls& c,
                                                 const mir::Expr& arg,
                                                 const std::string& role) {
  auto value = region_eval(c, arg);
  if (!value) c.refuse(role + " must be data-only and known at compile time");
  if (value->is_int) c.refuse(role + " must be a real vector");
  return std::move(value->r);
}

}  // namespace lower_detail
}  // namespace stanli
