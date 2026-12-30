#include <stanli/compile.hpp>
#include <stanli/large_stack.hpp>
#include <stanli/mir_decode.hpp>
#include <stanli/portable_mir_tags.hpp>

#include "mir_reader_internal.hpp"
#include "mir_tuples.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace stanli {
namespace {

bool is_space(char c) {
  return c == ' ' || c == '\n' || c == '\r' || c == '\t';
}

mir::Program decode_text(std::string_view text) {
  if (text.substr(0, mir::wire::kMagicSize) == mir::wire::kMagicV6)
    return mir::detail::read_portable_program(text);
  if (text.substr(0, 6) == "STANLI")
    throw std::runtime_error(
        "mir: portable MIR " + std::string(text.substr(0, 8)) +
        " is from a different stanli compiler; this runtime reads STANLI6; "
        "recompile the model");

  size_t first = 0;
  while (first < text.size() && is_space(text[first])) ++first;
  if (first == text.size()) throw mir::MirError("mir: empty input");
  throw mir::MirError(
      "mir: not portable MIR. stanli reads only the STANLI6 portable MIR "
      "that its own compiler writes: stanli-compile, stan_to_mir() in "
      "Python, or the embedded compiler. Stock stanc's s-expression MIR "
      "(--debug-optimized-mir) is no longer read");
}

// Deeply nested MIR decodes again on a large stack.
template <typename F>
mir::Program on_any_stack(const F& decode) {
  try {
    return decode();
  } catch (const NestingTooDeep&) {
  }
  try {
    return run_on_large_stack([&] { return decode(); });
  } catch (const NestingTooDeep& e) {
    throw CompileError(e.what());
  }
}

}  // namespace

mir::Program decode_program(std::string_view text) {
  return on_any_stack([&] { return decode_text(text); });
}

mir::Program decode_program_payload(std::string_view payload) {
  return on_any_stack(
      [&] { return mir::detail::read_portable_payload(payload); });
}

namespace {

void drain_print_items(std::vector<mir::PrintItem>& items) {
  while (!items.empty()) {
    mir::PrintItem item = std::move(items.back());
    items.pop_back();
    for (auto& child : item.components) items.push_back(std::move(child));
    item.components.clear();
  }
}

void push_expr_children(mir::Expr& e, std::vector<mir::Expr>& exprs) {
  for (auto& child : e.args) exprs.push_back(std::move(child));
  e.args.clear();
}

void drain_exprs(std::vector<mir::Expr>& exprs) {
  while (!exprs.empty()) {
    mir::Expr e = std::move(exprs.back());
    exprs.pop_back();
    push_expr_children(e, exprs);
  }
}

void push_sized_type_children(mir::SizedType& t,
                              std::vector<mir::Expr>& exprs) {
  for (auto& d : t.dims) exprs.push_back(std::move(d));
  t.dims.clear();
}

void push_transform_children(std::optional<mir::Transform>& opt,
                             std::vector<mir::Expr>& exprs) {
  if (!opt) return;
  for (auto& a : opt->args) exprs.push_back(std::move(a));
  opt->args.clear();
}

void drain_stmts(std::vector<mir::Stmt>& stmts, std::vector<mir::Expr>& exprs,
                 std::vector<mir::PrintItem>& items) {
  while (!stmts.empty()) {
    mir::Stmt s = std::move(stmts.back());
    stmts.pop_back();
    push_sized_type_children(s.decl_type, exprs);
    push_expr_children(s.init, exprs);
    push_transform_children(s.read_transform, exprs);
    for (auto& d : s.read_dims) exprs.push_back(std::move(d));
    s.read_dims.clear();
    for (auto& i : s.lhs_idx) exprs.push_back(std::move(i));
    s.lhs_idx.clear();
    push_expr_children(s.rhs, exprs);
    push_expr_children(s.target, exprs);
    for (auto& a : s.fn_args) exprs.push_back(std::move(a));
    s.fn_args.clear();
    for (auto& p : s.print_layout) items.push_back(std::move(p));
    s.print_layout.clear();
    push_transform_children(s.check_transform, exprs);
    push_transform_children(s.write_transform, exprs);
    push_expr_children(s.lower, exprs);
    push_expr_children(s.upper, exprs);
    push_expr_children(s.cond, exprs);
    for (auto& child : s.body) stmts.push_back(std::move(child));
    s.body.clear();
  }
}

void clear_program_iterative(mir::Program& program) {
  std::vector<mir::Stmt> stmts;
  std::vector<mir::Expr> exprs;
  std::vector<mir::PrintItem> items;
  auto move_stmts = [&](std::vector<mir::Stmt>& src) {
    for (auto& s : src) stmts.push_back(std::move(s));
    src.clear();
  };
  for (auto& [_, t] : program.input_vars) push_sized_type_children(t, exprs);
  move_stmts(program.prepare_data);
  move_stmts(program.log_prob);
  move_stmts(program.generate_quantities);
  move_stmts(program.transform_inits);
  for (auto& f : program.fun_defs) move_stmts(f.body);
  for (auto& o : program.output_vars) push_sized_type_children(o.type, exprs);
  if (program.tuples && program.tuples.use_count() == 1) {
    auto* ti = const_cast<mir::detail::TupleInterface*>(program.tuples.get());
    for (auto& [_, leaf] : ti->leaves) {
      push_sized_type_children(leaf.type, exprs);
      push_transform_children(leaf.read_transform, exprs);
      for (auto& d : leaf.read_dims) exprs.push_back(std::move(d));
      leaf.read_dims.clear();
    }
    program.tuples.reset();
  }
  drain_stmts(stmts, exprs, items);
  drain_exprs(exprs);
  drain_print_items(items);
}

}  // namespace

void destroy_program_safely(mir::Program&& program) noexcept {
  mir::Program owned = std::move(program);
  if (owned.nesting <= kInlineNesting) return;
  try {
    clear_program_iterative(owned);
  } catch (...) {
    if (!large_stack_unavailable()) {
      try {
        run_on_large_stack([&] { mir::Program dead = std::move(owned); });
      } catch (...) {
      }
    }
  }
}

}  // namespace stanli
