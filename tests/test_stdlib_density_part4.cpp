#include "test_stdlib_density_families.hpp"

namespace stdlib_density_test {

template void test_accuracy<SkewNormal>();
template void test_ieee_edges<SkewNormal>();
template void test_family<SkewNormal>();
template void test_accuracy<Loglogistic>();
template void test_ieee_edges<Loglogistic>();
template void test_family<Loglogistic>();

}  // namespace stdlib_density_test
