#include "test_stdlib_density_families.hpp"

namespace stdlib_density_test {

template void test_accuracy<BetaProportion>();
template void test_ieee_edges<BetaProportion>();
template void test_family<BetaProportion>();
template void test_accuracy<ChiSquare>();
template void test_ieee_edges<ChiSquare>();
template void test_family<ChiSquare>();
template void test_accuracy<InvChiSquare>();
template void test_ieee_edges<InvChiSquare>();
template void test_family<InvChiSquare>();
template void test_accuracy<ScaledInvChiSquare>();
template void test_ieee_edges<ScaledInvChiSquare>();
template void test_family<ScaledInvChiSquare>();
template void test_accuracy<Gumbel>();
template void test_ieee_edges<Gumbel>();
template void test_family<Gumbel>();
template void test_accuracy<DoubleExponential>();
template void test_ieee_edges<DoubleExponential>();
template void test_family<DoubleExponential>();
template void test_accuracy<Pareto>();
template void test_ieee_edges<Pareto>();
template void test_family<Pareto>();
template void test_accuracy<Uniform>();
template void test_ieee_edges<Uniform>();
template void test_family<Uniform>();
template void test_ieee_edges<VonMises>();
template void test_family<VonMises>();

}  // namespace stdlib_density_test
