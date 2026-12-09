// The densities of the Stan standard library (runtime/stdlib): their
// emitted terms (runtime/stdlib/gen) and their registration, which replaces
// the densities_*.cpp instantiation of Stan Math for these families.
#include "densities_impl.hpp"
#include "stdlib_density.hpp"

namespace stanli {
namespace stdlib {

#include "../stdlib/gen/weibull.inc"

}  // namespace stdlib

void register_stdlib_density_kernels() {
#define STANLI_REGISTER_STDLIB(code, fn, n, tier)                             \
  register_kernel(code,                                                       \
                  with_cached_micro(                                          \
                      Kernel{stdlib::density_fwd<stdlib::fn##_family>,        \
                             dens::density_bwd<n>, dens::density_scratch<n>}, \
                      dens::density_micro<n>));
  STANLI_STDLIB_DENSITY_LIST(STANLI_REGISTER_STDLIB)
#undef STANLI_REGISTER_STDLIB
}

}  // namespace stanli
