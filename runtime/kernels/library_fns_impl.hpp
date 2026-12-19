// Shared by the Stan Math library kernel pieces (library_fns.cpp,
// library_special.cpp, library_matrix_exp.cpp, library_qr.cpp,
// library_spectral.cpp, library_ginv.cpp): pure-double Eigen aliases and
// registration entry points. The kernels were one translation unit; they are
// split so that no piece needs more than about 3 GB to compile under GCC
// -g -O2 (the CRAN flags). Everything here except the registration entry
// points has internal linkage.
#ifndef STANLI_KERNELS_LIBRARY_FNS_IMPL_HPP
#define STANLI_KERNELS_LIBRARY_FNS_IMPL_HPP

#include <stanli/builtin_registry.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <stan/math/prim/fun/Eigen.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace stanli {
void register_kernel(uint16_t opcode, Kernel k);
void register_library_special_kernels();
void register_library_matrix_exp_kernels();
void register_library_qr_kernels();
void register_library_spectral_kernels();
void register_library_ginv_kernels();

namespace {

template <typename S>
using Vec = Eigen::Matrix<S, -1, 1>;
template <typename S>
using Mat = Eigen::Matrix<S, -1, -1>;
template <typename S>
using MapMat = Eigen::Map<Mat<S>>;
using CMapVec = Eigen::Map<const Vec<double>>;
using MapVec = Eigen::Map<Vec<double>>;
using CMapMat = Eigen::Map<const Mat<double>>;

}  // namespace
}  // namespace stanli

#endif  // STANLI_KERNELS_LIBRARY_FNS_IMPL_HPP
