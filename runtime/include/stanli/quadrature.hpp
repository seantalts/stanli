#ifndef STANLI_QUADRATURE_HPP
#define STANLI_QUADRATURE_HPP

#include <stanli/callback.hpp>

#include <cmath>
#include <limits>
#include <memory>
#include <string>

namespace stanli {

struct IslandProg;

struct QuadratureSpec : RetainedCallback {
  mir::QuadratureMethod method = mir::QuadratureMethod::Integrate1D;
  double relative_tolerance = std::sqrt(std::numeric_limits<double>::epsilon());
  double absolute_tolerance = 0.0;
  int max_steps = 15;
  int parameter_count = 0;
  std::shared_ptr<const IslandProg> direct_adj;
  std::string direct_adj_why;
  bool direct_adj_enabled = false;
};

}  // namespace stanli

#endif
