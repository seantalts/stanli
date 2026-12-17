// x86-64 emitter (placeholder until the x86 backend lands).
#include "backend.hpp"

namespace microjit {
std::unique_ptr<Emitter> make_x64_emitter(const Target&, const RegInfo&) {
  return nullptr;
}
}  // namespace microjit
