// The Stan standard-library densities with matrix and vector arguments
// (runtime/stdlib/matrix): Stan functions that stanc compiled to one portable
// MIR program (tools/stdlib_emit/gen_stdlib_matrix.py), which the MIR
// lowering inlines at a density's call site in place of a kernel.
//
// A family <base> (the file runtime/stdlib/matrix/<base>.stanfunctions) is
// the density <base>_lpdf. Its functions, found by name, each take the
// density's arguments in order:
//
//   void <base>_check(args...)     Stan Math's argument checks, in its order.
//                                  reject() raises std::domain_error and
//                                  fatal_error() std::invalid_argument, as
//                                  Stan Math's checks do.
//   real <base>_term(args...)      a summand that Stan Math adds only without
//                                  propto (include_summand<propto>)
//   real <base>_term_<i>[_<j>...](args...)
//                                  a summand that Stan Math adds without
//                                  propto or when any of the 1-based
//                                  arguments i, j, ... is autodiff
//                                  (include_summand<propto, T_i, T_j, ...>)
//
// Helpers that these call are named stdlib_*. A name may have overloads, one
// per argument shape (an array of vectors or one vector); the call's
// argument types pick one.
#ifndef STANLI_STDLIB_MATRIX_HPP
#define STANLI_STDLIB_MATRIX_HPP

#include <stanli/mir.hpp>

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace stanli {

struct StdlibMatrixFamily {
  // Every function of the program, families and helpers, keyed as the
  // lowering keys a model's functions (mir::function_key).
  const std::map<std::string, const mir::FunDef*>* funs = nullptr;
  // The overloads of <base>_check; may be empty.
  std::vector<const mir::FunDef*> check;
  struct Term {
    // Bit k: the term is kept under propto when argument k is autodiff.
    // Zero: kept only without propto.
    uint32_t gate = 0;
    std::vector<const mir::FunDef*> overloads;
  };
  std::vector<Term> terms;
};

// The family of a density name (<base>_lpdf), or null.
const StdlibMatrixFamily* stdlib_matrix_family(std::string_view density);

// The overload of `candidates` whose formals take arguments of these types
// (an int where a real is declared, too), or null.
const mir::FunDef* stdlib_matrix_overload(
    const std::vector<const mir::FunDef*>& candidates,
    const std::vector<mir::UnsizedView>& args);

}  // namespace stanli

#endif
