// The densities models lean on that keep a Stan Math kernel (student_t's
// is in densities_rest_b.cpp; the rest are runtime/stdlib families);
// hand-written shapes live in their own shards.
//
// One of the density shards: see densities_impl.hpp for why they
// are split and what they share.
#include "densities_impl.hpp"

namespace stanli {
namespace dens {

STANLI_SCALAR_DENSITY_LIST_COMMON_A(STANLI_DEFINE_DENSITY_FWD)

}  // namespace dens
}  // namespace stanli
