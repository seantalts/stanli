// Front-door desugaring of Stan `complex` types, variables, expressions,
// statements, user functions, and CmdStan I/O boundaries into pure real
// `(re, im)` pairs before StanLIR lowering, AD, optimization, or veclift JIT.
#ifndef STANLI_MIR_DESUGAR_COMPLEX_HPP
#define STANLI_MIR_DESUGAR_COMPLEX_HPP

#include <stanli/mir.hpp>

namespace stanli {
namespace mir {

void desugar_complex(Program& program);

}  // namespace mir
}  // namespace stanli

#endif
