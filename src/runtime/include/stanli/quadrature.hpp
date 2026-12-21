#ifndef STANLI_QUADRATURE_HPP
#define STANLI_QUADRATURE_HPP

#include <stanli/callback.hpp>

#include <cmath>
#include <limits>
#include <memory>
#include <string>

namespace stanli {

struct QuadratureSpec : RetainedCallback {
  mir::QuadratureMethod method = mir::QuadratureMethod::Integrate1D;
  double relative_tolerance = std::sqrt(std::numeric_limits<double>::epsilon());
  double absolute_tolerance = 0.0;
  int max_steps = 15;
  int parameter_count = 0;
  // `prog` again when its Jacobian may replace the nested var gradient.
  std::shared_ptr<const ir::StanLirProgram> direct_adj;
  std::string direct_adj_why;
  bool direct_adj_enabled = false;
};

}  // namespace stanli

#endif
