// Tests on MIR statements that the MIR interpreter (mir_interp.cpp) and the
// MIR-to-StanLIR lowering (stanlir_lower_mir.cpp) both make, stated once.
// Each caller reports a failed test in its own way.
//
// The helpers live in their own namespace and are called qualified, so an
// unqualified call with mir:: arguments never finds them by argument-dependent
// lookup in the unity bundles that compile these sources.
#pragma once

#include <stanli/mir.hpp>

#include <cstddef>

namespace stanli {
namespace mir_common {

// Whether `s` has `arity` arguments and the first two are string literals,
// the function name and the variable name that stanc3 passes to the size
// and bound checks (FnValidateSize*, check_greater_or_equal).
inline bool named_check_args(const mir::Stmt& s, size_t arity) {
  return s.fn_args.size() == arity && s.fn_args[0].kind == mir::Expr::LitStr &&
         s.fn_args[1].kind == mir::Expr::LitStr;
}

// Whether `s` is check_matching_dims(function, name1, x1, name2, x2) with
// its three names as string literals.
inline bool matching_dims_args(const mir::Stmt& s) {
  return named_check_args(s, 5) && s.fn_args[3].kind == mir::Expr::LitStr;
}

// Whether a message argument is fixed6(x), which a stdlib message prints
// as std::to_string(x).
inline bool fixed6_argument(const mir::Expr& a) {
  return a.kind == mir::Expr::FunApp && a.fn_lib == mir::Expr::Lib::StanLib &&
         a.name == "fixed6" && a.args.size() == 1;
}

}  // namespace mir_common
}  // namespace stanli
