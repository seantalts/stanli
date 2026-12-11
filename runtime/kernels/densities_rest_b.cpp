// The other half of the long tail of densities, and student_t, whose grid
// is compiled only beside its fused kernel (STANLI_STAN_DENSITY_ORACLE).
//
// One of the density shards: see densities_impl.hpp for why they
// are split and what they share.
#include "densities_impl.hpp"

namespace stanli {
namespace dens {

STANLI_SCALAR_DENSITY_LIST_REST_B(STANLI_DEFINE_DENSITY_FWD)

}  // namespace dens
}  // namespace stanli
