#include "test_stdlib_density_families.hpp"

namespace stdlib_density_test {

template void test_accuracy<SkewDoubleExponential>();
template void test_ieee_edges<SkewDoubleExponential>();
template void test_family<SkewDoubleExponential>();
template void test_accuracy<Weibull>();
template void test_ieee_edges<Weibull>();
template void test_family<Weibull>();

}  // namespace stdlib_density_test
