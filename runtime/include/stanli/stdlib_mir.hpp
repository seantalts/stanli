// The Stan standard library that stanli runs in place of Stan Math:
// runtime/stdlib, Stan functions that stanc --stdlib compiled to portable
// MIR, one program per file (tools/stdlib_emit/gen_stdlib_mir.py), each
// decoded lazily the first time that a call names one of its functions. The
// MIR
// lowering (Lowerer::stdlib_call) and the MIR interpreter
// (MirInterp::stdlib_call) inline a stdlib function where a model calls the
// Stan function of the same name with arguments that one of its overloads
// takes. runtime/stdlib/README.md says how the functions are written: their
// intrinsics (any_empty, stanli_idx, fixed6, ldlt_d), their
// check helpers and @vjp.
#ifndef STANLI_STDLIB_MIR_HPP
#define STANLI_STDLIB_MIR_HPP

#include <stanli/mir.hpp>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace stanli {

// The functions that a stdlib function's calls name: those of the program
// that defines `name`, keyed as the lowering keys a model's functions
// (mir::function_key). Each file of runtime/stdlib/matrix, scalar and
// special compiles to its own program, with the common/ and special/ files
// that it calls, and a program is decoded the first time a call names one
// of its functions.
const std::map<std::string, const mir::FunDef*>& stdlib_functions(
    std::string_view name);

// The overload of the stdlib function `name` that a call with arguments of
// these types runs, or null when the stdlib has none (a name it does not
// define is answered without decoding the program).
//
// An overload takes an argument of its own type, or an int where it
// declares a real. A function with real and vector forms of the same arity
// is elementwise, and `*elementwise` says that this call runs its vector
// form: containers of one type (vectors, row vectors, matrices, arrays)
// run it on their elements in storage order, and the result takes the
// containers' shape. The caller checks that the containers have the same
// extents and otherwise calls Stan Math, whose size check rejects the
// call. Containers of different types find no overload.
const mir::FunDef* stdlib_overload(std::string_view name,
                                   const std::vector<mir::UnsizedView>& args,
                                   bool* elementwise);

// Whether a function of this name has @vjp or calls one that does. A
// solver callback differentiates what it calls, which would lose such a
// function's pullback, so a callback calls Stan Math's function instead.
bool stdlib_reaches_vjp(std::string_view name);

// The intrinsics that stanc --stdlib types, which only a stdlib function
// calls.
bool stdlib_intrinsic(std::string_view name);

// A density, CDF or LPMF of scalar arguments that runtime/stdlib/scalar
// defines under the name of a Stan Math function (STANLI_STDLIB_DENSITY_LIST,
// _LPMF_LIST and _CDF_LIST in optable.hpp). It has no kernel.
//
// A model's call of one stays a kernel call through the passes that match
// density calls (pass_reroll_densities and the sums of density runs).
// pass_inline_stdlib_densities then lowers every call from the parts below,
// and MirInterp::stdlib_density_eval runs the same parts. A vectorized call
// runs each check over every element, in argument order, before the terms,
// as Stan Math does.
//
// The function's statements must come in this order, which the splitter in
// stdlib_mir.cpp checks when it first decodes the density:
//   1. Stan Math's argument checks (calls of the helpers in
//      common/checks.stanfunctions) and optional `if (any_empty()) return 0;`
//      in the order in which Stan Math runs them;
//   2. support guards, `if (cond) return negative_infinity();`;
//   3. the terms: any statements that end in a return. For propto calls,
//      StanLIR automatically prunes top-level additive Stage::Data terms.
struct StdlibDensity {
  const mir::FunDef* f = nullptr;
  // The functions that its parts' calls name (stdlib_functions).
  const std::map<std::string, const mir::FunDef*>* funs = nullptr;
  uint16_t opcode = 0;
  // The arguments that are ints, which come first.
  int n_int = 0;
  // Where Stan Math runs the checks relative to its two returns of 0.
  enum class Order : uint8_t {
    First,
    AfterEmpty,
    AfterBoth
  } order = Order::First;
  // A _cdf, _lcdf or _lccdf, which has no propto; a _cdf multiplies the
  // elements' values.
  bool no_propto = false;
  bool multiplicative = false;
  struct Check {
    mir::FunDef fn;  // void, its one statement
    // The arguments that it reads, as bits.
    uint32_t args = 0;
    // The argument that its message names: stanli_idx() counts that
    // argument's elements.
    int named = 0;
  };
  std::vector<Check> checks;
  // All real arguments (0 for _cdf/_lcdf/_lccdf): a propto call with none
  // of these autodiff returns 0 without running support or terms.
  uint32_t propto_args = 0;
  // int(args): whether the element is outside the support, the guards'
  // conditions joined by ||. Null without a guard.
  std::optional<mir::FunDef> support;
  uint32_t support_args = 0;
  // real(args): the terms, with the statements before them.
  mir::FunDef terms;
};

// Whether the stdlib defines a scalar density of this Stan name, answered
// without decoding the program. A model's call of one lowers to the
// density's kernel call, which pass_inline_stdlib_densities replaces.
bool stdlib_density_name(std::string_view name);
// The int arguments of the scalar density of this opcode, or -1 when the
// stdlib defines none, answered without decoding the program.
int stdlib_density_n_int(uint16_t opcode);
// The scalar density of this opcode, or of this Stan name, or null. Built
// on first use; a function that does not have the shape above throws
// std::logic_error, naming it.
const StdlibDensity* stdlib_density(uint16_t opcode);
const StdlibDensity* stdlib_density(std::string_view name);
// The terms of `d` for a propto call whose autodiff arguments are `active`
// (bits over d's arguments), as the MIR interpreter runs them: each
// additive term of the result that reads none of them becomes 0. These are
// the terms that pass_inline_stdlib_densities drops (prune_additive_terms
// with DropIfDisjoint). Built on first use for each mask.
const mir::FunDef& stdlib_density_propto_terms(const StdlibDensity& d,
                                               uint32_t active);
// The same for a @vectorize user density `f` (mir::propto_user_density):
// the body that both the lowering and the MIR interpreter run for a propto
// call of it. Only a body whose early returns all return a non-finite
// constant (support guards) loses terms; a term's dependence on the
// arguments includes the conditions and loops that decide it. A dropped
// term that may throw is still evaluated, into a local, before its
// statement. Otherwise `f` whole.
std::unique_ptr<mir::FunDef> user_density_propto_terms(const mir::FunDef& f,
                                                       uint32_t active);
// Every scalar density that runtime/stdlib defines, in opcode order.
std::vector<const StdlibDensity*> stdlib_densities();

// ldlt_d(a): the diagonal D of Eigen's pivoted LDLT of the lower triangle
// of a (n x n column-major), the factorization that Stan Math's LDLT_factor
// and check_pos_definite compute, in pivot order. Values only: a check reads
// it, and it has no derivative. Both engines call this one function.
void stdlib_ldlt_d(const double* data, int64_t n, double* out);

}  // namespace stanli

#endif
