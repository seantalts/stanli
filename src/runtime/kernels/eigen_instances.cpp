// The one instantiation of the Eigen kernels that
// runtime/include/stanli/eigen_instances.hpp declares `extern template` in
// the other sources.
#define STANLI_EIGEN_INSTANCES_DEFINE
#include <stanli/eigen_instances.hpp>

#if defined(__GNUC__) && !defined(_MSC_VER)
namespace Eigen {
namespace internal {
#define STANLI_EIGEN_INSTANTIATE(...) template struct __VA_ARGS__;
STANLI_EIGEN_DOUBLE_INSTANCES(STANLI_EIGEN_INSTANTIATE)
#undef STANLI_EIGEN_INSTANTIATE
}  // namespace internal
STANLI_EIGEN_DOUBLE_FACTORIZATIONS(template)
}  // namespace Eigen
#endif
