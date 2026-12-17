// The C++ JIT's FOR_BLOCK loops (see jit_microjit_emit.hpp).
#include "jit_microjit_emit.hpp"

namespace stanli {
namespace ir {
namespace cppjit {

bool Emitter::lower_block_for(OpId, const Op&, int) { return false; }

}  // namespace cppjit
}  // namespace ir
}  // namespace stanli
