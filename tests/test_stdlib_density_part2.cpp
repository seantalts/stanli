#include "test_stdlib_density_families.hpp"

namespace stdlib_density_test {

template void test_accuracy<ExpModNormal>();
template void test_ieee_edges<ExpModNormal>();
template void test_family<ExpModNormal>();
template void test_accuracy<InvGamma>();
template void test_ieee_edges<InvGamma>();
template void test_family<InvGamma>();
template void test_accuracy<Frechet>();
template void test_ieee_edges<Frechet>();
template void test_family<Frechet>();

}  // namespace stdlib_density_test
