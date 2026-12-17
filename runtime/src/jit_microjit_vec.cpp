// The C++ JIT's lowering of ops on vectors of any length (see
// jit_microjit_emit.hpp).
#include "jit_microjit_emit.hpp"

namespace stanli {
namespace ir {
namespace cppjit {

bool Emitter::lower_vec(OpId, const Op&, int) { return false; }

}  // namespace cppjit
}  // namespace ir
}  // namespace stanli
