// Explicit template instantiations for MirInterp<double> and
// MirInterp<stan::math::var>. Keeps the 8 runtime TUs and test TUs that
// include mir_interp.hpp from each emitting duplicate copies of the 3,700-line
// interpreter.
#include <stanli/mir_interp.hpp>

namespace stanli {

template class MirInterp<double>;
template class MirInterp<stan::math::var>;

}  // namespace stanli
