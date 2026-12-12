// The Stan standard library that stanli runs in place of Stan Math:
// runtime/stdlib, Stan functions that stanc --stdlib compiled to one
// portable MIR program (tools/stdlib_emit/gen_stdlib_mir.py). The MIR
// lowering (Lowerer::stdlib_call) and the MIR interpreter
// (MirInterp::stdlib_call) inline a stdlib function where a model calls the
// Stan function of the same name with arguments that one of its overloads
// takes. runtime/stdlib/README.md says how the functions are written: their
// intrinsics (include_summand, any_empty, stanli_idx, fixed6, ldlt_d), their
// check helpers and @vjp.
#ifndef STANLI_STDLIB_MIR_HPP
#define STANLI_STDLIB_MIR_HPP

#include <stanli/mir.hpp>

#include <Eigen/Dense>

#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace stanli {

// Every function of the program, keyed as the lowering keys a model's
// functions (mir::function_key): a stdlib function calls the others.
const std::map<std::string, const mir::FunDef*>& stdlib_functions();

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

// ldlt_d(a): the diagonal D of Eigen's pivoted LDLT of the lower triangle
// of a, the factorization that Stan Math's LDLT_factor and
// check_pos_definite compute, in pivot order. Values only: a check reads it,
// and it has no derivative. Both engines call this one function.
Eigen::VectorXd stdlib_ldlt_d(const Eigen::MatrixXd& a);

}  // namespace stanli

#endif
